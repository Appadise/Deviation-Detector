from __future__ import annotations

import json
import pickle
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def runs_root(base_dir: Path) -> Path:
    return ensure_dir(base_dir / "runs")


def run_dir(base_dir: Path, run_id: str) -> Path:
    return runs_root(base_dir) / run_id


def run_meta_path(base_dir: Path, run_id: str) -> Path:
    return run_dir(base_dir, run_id) / "run.json"


def run_model_path(base_dir: Path, run_id: str) -> Path:
    return run_dir(base_dir, run_id) / "model_artifact.pkl"


def run_inputs_dir(base_dir: Path, run_id: str) -> Path:
    return ensure_dir(run_dir(base_dir, run_id) / "inputs")


def run_outputs_dir(base_dir: Path, run_id: str) -> Path:
    return ensure_dir(run_dir(base_dir, run_id) / "outputs")


def run_feedback_dir(base_dir: Path, run_id: str) -> Path:
    return ensure_dir(run_dir(base_dir, run_id) / "feedback")


def run_labels_path(base_dir: Path, run_id: str) -> Path:
    return run_feedback_dir(base_dir, run_id) / "labels.csv"


def run_training_review_path(base_dir: Path, run_id: str) -> Path:
    return run_feedback_dir(base_dir, run_id) / "training_review.json"


def safe_name(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_", ".") else "_" for ch in value.strip())
    cleaned = cleaned.strip("._")
    return cleaned or "file"


def _serialize_run_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "run_id": payload.get("run_id"),
        "name": payload.get("name"),
        "model_ready": bool(payload.get("model_ready", False)),
        "created_at": payload.get("created_at"),
        "updated_at": payload.get("updated_at"),
        "last_trained_at": payload.get("last_trained_at"),
        "last_scored_at": payload.get("last_scored_at"),
        "latest_training_file": payload.get("latest_training_file"),
        "latest_scoring_file": payload.get("latest_scoring_file"),
        "latest_output_file": payload.get("latest_output_file"),
        "feedback_count": int(payload.get("feedback_count", 0)),
        "metadata": payload.get("metadata", {}),
    }


def create_run(base_dir: Path, name: str | None = None) -> dict[str, Any]:
    run_id = uuid.uuid4().hex[:12]
    run_path = ensure_dir(run_dir(base_dir, run_id))
    ensure_dir(run_inputs_dir(base_dir, run_id))
    ensure_dir(run_outputs_dir(base_dir, run_id))
    ensure_dir(run_feedback_dir(base_dir, run_id))
    run_name = (name or "").strip() or f"Deviation Detector {run_id}"
    payload = {
        "run_id": run_id,
        "name": run_name,
        "model_ready": False,
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "last_trained_at": None,
        "last_scored_at": None,
        "latest_training_file": None,
        "latest_scoring_file": None,
        "latest_output_file": None,
        "feedback_count": 0,
        "metadata": {},
    }
    run_meta_path(base_dir, run_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FlowGuard][Storage] run created run_id={run_id} path={run_path}")
    return _serialize_run_summary(payload)


def read_run(base_dir: Path, run_id: str) -> dict[str, Any] | None:
    path = run_meta_path(base_dir, run_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def save_run(base_dir: Path, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    payload["run_id"] = run_id
    payload["updated_at"] = utc_now()
    ensure_dir(run_dir(base_dir, run_id))
    ensure_dir(run_inputs_dir(base_dir, run_id))
    ensure_dir(run_outputs_dir(base_dir, run_id))
    ensure_dir(run_feedback_dir(base_dir, run_id))
    run_meta_path(base_dir, run_id).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FlowGuard][Storage] run saved run_id={run_id}")
    return _serialize_run_summary(payload)


def delete_run(base_dir: Path, run_id: str) -> None:
    target = run_dir(base_dir, run_id)
    if not target.exists():
        raise FileNotFoundError(f"Run not found: {run_id}")
    shutil.rmtree(target, ignore_errors=True)
    print(f"[FlowGuard][Storage] run deleted run_id={run_id} path={target}")


def list_runs(base_dir: Path) -> list[dict[str, Any]]:
    root = runs_root(base_dir)
    items: list[dict[str, Any]] = []
    for child in root.iterdir():
        if child.is_dir():
            payload = read_run(base_dir, child.name)
            if payload is not None:
                items.append(_serialize_run_summary(payload))
    items.sort(key=lambda item: item.get("updated_at") or "", reverse=True)
    print(f"[FlowGuard][Storage] list_runs count={len(items)}")
    return items


def save_uploaded_input(base_dir: Path, run_id: str, stage: str, filename: str, raw: bytes) -> Path:
    inputs_dir = run_inputs_dir(base_dir, run_id)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_filename = safe_name(filename or f"{stage}.csv")
    path = inputs_dir / f"{timestamp}_{stage}_{safe_filename}"
    path.write_bytes(raw)
    print(f"[FlowGuard][Storage] uploaded input saved run_id={run_id} path={path}")
    return path


def save_model_artifact(base_dir: Path, run_id: str, artifact: dict[str, Any]) -> Path:
    path = run_model_path(base_dir, run_id)
    ensure_dir(path.parent)
    with path.open("wb") as handle:
        pickle.dump(artifact, handle)
    print(f"[FlowGuard][Storage] model artifact saved run_id={run_id} path={path}")
    return path


def load_model_artifact(base_dir: Path, run_id: str) -> dict[str, Any] | None:
    path = run_model_path(base_dir, run_id)
    if not path.exists():
        print(f"[FlowGuard][Storage] model artifact missing run_id={run_id}")
        return None
    with path.open("rb") as handle:
        artifact = pickle.load(handle)
    print(f"[FlowGuard][Storage] model artifact loaded run_id={run_id} path={path}")
    return artifact


def save_scored_output(base_dir: Path, run_id: str, frame: pd.DataFrame, prefix: str = "scored") -> Path:
    outputs_dir = run_outputs_dir(base_dir, run_id)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = outputs_dir / f"{timestamp}_{prefix}.csv"
    frame.to_csv(path, index=False)
    print(f"[FlowGuard][Storage] scored output saved run_id={run_id} path={path}")
    return path


def latest_output_file(base_dir: Path, run_id: str) -> Path | None:
    outputs_dir = run_outputs_dir(base_dir, run_id)
    files = sorted(outputs_dir.glob("*.csv"))
    if not files:
        print(f"[FlowGuard][Storage] latest output missing run_id={run_id}")
        return None
    latest = files[-1]
    print(f"[FlowGuard][Storage] latest output resolved run_id={run_id} path={latest}")
    return latest


def load_labels(base_dir: Path, run_id: str) -> pd.DataFrame:
    path = run_labels_path(base_dir, run_id)
    if not path.exists():
        print(f"[FlowGuard][Storage] labels missing run_id={run_id}")
        return pd.DataFrame(
            columns=[
                "feedback_id",
                "created_at",
                "case_id",
                "entity_id",
                "timestamp",
                "event_type",
                "label",
                "note",
            ]
        )
    frame = pd.read_csv(path)
    print(f"[FlowGuard][Storage] labels loaded run_id={run_id} rows={len(frame)}")
    return frame


def save_label(base_dir: Path, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    frame = load_labels(base_dir, run_id)
    feedback_id = uuid.uuid4().hex[:16]
    row = {
        "feedback_id": feedback_id,
        "created_at": utc_now(),
        "case_id": str(payload.get("case_id") or ""),
        "entity_id": str(payload.get("entity_id") or ""),
        "timestamp": str(payload.get("timestamp") or ""),
        "event_type": str(payload.get("event_type") or ""),
        "label": str(payload.get("label") or ""),
        "note": str(payload.get("note") or ""),
    }
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    frame.to_csv(run_labels_path(base_dir, run_id), index=False)
    print(f"[FlowGuard][Storage] label saved run_id={run_id} feedback_id={feedback_id}")
    return row


def save_training_review(base_dir: Path, run_id: str, payload: dict[str, Any]) -> Path:
    path = run_training_review_path(base_dir, run_id)
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[FlowGuard][Storage] training review saved run_id={run_id} path={path}")
    return path


def load_training_review(base_dir: Path, run_id: str) -> dict[str, Any]:
    path = run_training_review_path(base_dir, run_id)
    if not path.exists():
        print(f"[FlowGuard][Storage] training review missing run_id={run_id}")
        return {"run_id": run_id, "items": [], "generated_at": None}
    payload = json.loads(path.read_text(encoding="utf-8"))
    print(f"[FlowGuard][Storage] training review loaded run_id={run_id}")
    return payload