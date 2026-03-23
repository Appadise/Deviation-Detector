from __future__ import annotations

import re
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "event_type"]

STRING_COLUMNS = [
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
]

NUMERIC_COLUMNS = [
    "quantity",
    "expected_quantity",
    "weight",
    "expected_weight",
    "order_value",
    "scan_confidence",
    "time_since_prev_event_minutes",
    "time_to_next_event_minutes",
]

OPTIONAL_COLUMNS = STRING_COLUMNS + NUMERIC_COLUMNS + ["label"]

COLUMN_ALIASES = {
    "timestamp": [
        "timestamp",
        "event_time",
        "occurred_at",
        "created_at",
        "datetime",
        "time",
        "event_timestamp",
        "time_timestamp",
        "time:timestamp",
    ],
    "case_id": [
        "case_id",
        "case_concept_name",
        "case:concept:name",
        "trace_id",
        "journey_id",
        "process_id",
        "workflow_id",
        "session_id",
        "ticket_id",
        "claim_id",
        "application_id",
        "transaction_id",
        "purchase_item_id",
        "case_purchasing_document",
        "purchasing_document",
    ],
    "entity_id": [
        "entity_id",
        "item_id",
        "unit_id",
        "tracking_item_id",
        "object_id",
        "record_id",
        "document_line_id",
        "case_item",
        "item",
        "product_instance_id",
    ],
    "entity_type": [
        "entity_type",
        "object_type",
        "flow_type",
        "journey_type",
        "level",
        "item_type",
        "case_item_type",
    ],
    "product_id": [
        "product_id",
        "product_unit_id",
        "article_id",
        "material_id",
        "case_item",
        "item",
    ],
    "sku": [
        "sku",
        "sku_id",
        "item_sku",
        "product_sku",
        "material_code",
        "article_code",
    ],
    "parcel_id": [
        "parcel_id",
        "package_id",
        "tracking_id",
        "tracking_number",
        "shipment_parcel_id",
        "shipment_id",
    ],
    "order_id": [
        "order_id",
        "commerce_order_id",
        "sales_order_id",
        "purchase_order_id",
        "document_id",
        "purchasing_document",
        "case_purchasing_document",
    ],
    "event_type": [
        "event_type",
        "event_name",
        "status",
        "step",
        "stage",
        "activity",
        "activity_name",
        "concept_name",
        "concept:name",
    ],
    "location": [
        "location",
        "site",
        "hub",
        "node",
        "station",
        "branch",
        "facility",
        "plant",
    ],
    "carrier": [
        "carrier",
        "carrier_name",
        "logistics_provider",
        "transport_provider",
    ],
    "route_code": [
        "route_code",
        "route",
        "lane",
        "route_id",
        "path_code",
    ],
    "operator_id": [
        "operator_id",
        "employee_id",
        "worker_id",
        "scanner_user_id",
        "resource",
        "org_resource",
        "org:resource",
        "user",
        "actor",
    ],
    "warehouse_id": [
        "warehouse_id",
        "warehouse",
        "fulfillment_center",
        "fc_id",
        "depot_id",
        "source_system",
    ],
    "quantity": [
        "quantity",
        "qty",
        "actual_quantity",
        "units",
        "item_count",
    ],
    "expected_quantity": [
        "expected_quantity",
        "planned_quantity",
        "expected_qty",
        "ordered_quantity",
    ],
    "weight": [
        "weight",
        "actual_weight",
        "package_weight",
    ],
    "expected_weight": [
        "expected_weight",
        "planned_weight",
        "declared_weight",
    ],
    "order_value": [
        "order_value",
        "value",
        "basket_value",
        "shipment_value",
        "amount",
        "transaction_amount",
        "cumulative_net_worth_eur",
        "cumulative_net_worth_(eur)",
    ],
    "scan_confidence": [
        "scan_confidence",
        "confidence",
        "read_confidence",
    ],
    "previous_event_type": [
        "previous_event_type",
        "prev_event_type",
        "prior_event_type",
    ],
    "next_event_type": [
        "next_event_type",
        "following_event_type",
    ],
    "customer_segment": [
        "customer_segment",
        "segment",
        "account_segment",
    ],
    "label": [
        "label",
        "target",
        "fraud_label",
        "is_fraud",
        "class",
    ],
    "time_since_prev_event_minutes": [
        "time_since_prev_event_minutes",
        "minutes_since_previous",
        "lag_minutes",
        "minutes_since_previous_event",
    ],
    "time_to_next_event_minutes": [
        "time_to_next_event_minutes",
        "minutes_to_next",
        "lead_minutes",
        "minutes_to_next_event",
    ],
}

SCHEMA_REFERENCE = [
    {"name": "timestamp", "required": True, "type": "datetime", "description": "Event timestamp"},
    {"name": "event_type", "required": True, "type": "string", "description": "Process activity or step"},
    {"name": "case_id", "required": False, "type": "string", "description": "Case or journey identifier used for sequence learning"},
    {"name": "entity_id", "required": False, "type": "string", "description": "Tracked entity identifier if different from case_id"},
    {"name": "entity_type", "required": False, "type": "string", "description": "Entity class such as item, parcel, order, claim, application"},
    {"name": "product_id", "required": False, "type": "string", "description": "Optional product or line-item identifier"},
    {"name": "sku", "required": False, "type": "string", "description": "Optional SKU or product family"},
    {"name": "parcel_id", "required": False, "type": "string", "description": "Optional parcel or shipment identifier"},
    {"name": "order_id", "required": False, "type": "string", "description": "Optional order or document identifier"},
    {"name": "location", "required": False, "type": "string", "description": "Optional site or location"},
    {"name": "carrier", "required": False, "type": "string", "description": "Optional carrier or transport provider"},
    {"name": "route_code", "required": False, "type": "string", "description": "Optional route or lane identifier"},
    {"name": "operator_id", "required": False, "type": "string", "description": "Optional user, actor, or resource"},
    {"name": "warehouse_id", "required": False, "type": "string", "description": "Optional warehouse or source system identifier"},
    {"name": "quantity", "required": False, "type": "number", "description": "Observed quantity"},
    {"name": "expected_quantity", "required": False, "type": "number", "description": "Expected quantity"},
    {"name": "weight", "required": False, "type": "number", "description": "Observed weight"},
    {"name": "expected_weight", "required": False, "type": "number", "description": "Expected weight"},
    {"name": "order_value", "required": False, "type": "number", "description": "Associated amount or value"},
    {"name": "scan_confidence", "required": False, "type": "number", "description": "Confidence score from 0 to 1"},
    {"name": "label", "required": False, "type": "string", "description": "Optional supervised label such as normal or fraud"},
]

GENERIC_FALLBACK_CANDIDATES = {
    "case_id": ["case_id", "order_id", "parcel_id", "entity_id", "product_id"],
    "entity_id": ["entity_id", "case_id", "product_id", "parcel_id", "order_id"],
    "product_id": ["product_id", "entity_id", "case_id"],
    "order_id": ["order_id", "case_id"],
    "parcel_id": ["parcel_id"],
    "operator_id": ["operator_id"],
    "location": ["location", "warehouse_id"],
    "carrier": ["carrier"],
    "route_code": ["route_code"],
    "warehouse_id": ["warehouse_id"],
    "customer_segment": ["customer_segment"],
    "sku": ["sku", "product_id"],
}


def normalize_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", str(value).strip().lower())
    return normalized.strip("_")


def _first_non_empty_series(frame: pd.DataFrame, candidates: list[str]) -> pd.Series | None:
    for candidate in candidates:
        if candidate in frame.columns:
            series = frame[candidate]
            if series.notna().any():
                return series
    return None


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = frame.rename(columns={column: normalize_name(str(column)) for column in frame.columns})

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in renamed.columns:
            continue
        for alias in aliases:
            alias_name = normalize_name(alias)
            if alias_name in renamed.columns:
                renamed = renamed.rename(columns={alias_name: canonical})
                break

    for target, candidates in GENERIC_FALLBACK_CANDIDATES.items():
        if target not in renamed.columns:
            fallback = _first_non_empty_series(renamed, candidates)
            if fallback is not None:
                renamed[target] = fallback

    if "entity_type" not in renamed.columns:
        renamed["entity_type"] = "record"

    if "entity_id" not in renamed.columns:
        if "case_id" in renamed.columns:
            renamed["entity_id"] = renamed["case_id"]
        elif "product_id" in renamed.columns:
            renamed["entity_id"] = renamed["product_id"]
        elif "order_id" in renamed.columns:
            renamed["entity_id"] = renamed["order_id"]

    if "product_id" not in renamed.columns and "entity_id" in renamed.columns:
        renamed["product_id"] = renamed["entity_id"]

    return renamed


def ensure_core_columns(frame: pd.DataFrame) -> pd.DataFrame:
    prepared = frame.copy()

    for column in STRING_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = ""

    for column in NUMERIC_COLUMNS:
        if column not in prepared.columns:
            prepared[column] = 0

    if "label" not in prepared.columns:
        prepared["label"] = ""

    return prepared


def validate_required_columns(frame: pd.DataFrame) -> list[str]:
    missing: list[str] = []
    for column in REQUIRED_COLUMNS:
        if column not in frame.columns:
            missing.append(column)

    has_case = "case_id" in frame.columns and frame["case_id"].notna().any()
    has_entity = "entity_id" in frame.columns and frame["entity_id"].notna().any()
    if not has_case and not has_entity:
        missing.append("case_id_or_entity_id")

    return missing


def schema_payload() -> dict[str, Any]:
    return {
        "required_columns": REQUIRED_COLUMNS + ["case_id_or_entity_id"],
        "optional_columns": OPTIONAL_COLUMNS,
        "aliases": COLUMN_ALIASES,
        "reference": SCHEMA_REFERENCE,
    }