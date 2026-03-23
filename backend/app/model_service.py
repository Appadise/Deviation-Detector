from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_CONTAMINATION
from .ml import score_frame, score_single_record, train_model_from_frame
from .storage import (
    create_run,
    delete_run,
    latest_output_file,
    list_runs,
    load_labels,
    load_model_artifact,
    load_training_review,
    read_run,
    save_label,
    save_model_artifact,
    save_run,
    save_scored_output,
    save_training_review,
    save_uploaded_input,
    utc_now,
)


class FlowGuardModelService:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self._artifact_cache: dict[str, dict[str, Any]] = {}
        print("[FlowGuard][Service] FlowGuardModelService initialized")
        print(f"[FlowGuard][Service] data_dir={self.data_dir}")

    def create_run(self, name: str | None = None) -> dict[str, Any]:
        print("[FlowGuard][Service] create_run called")
        return create_run(self.data_dir, name)

    def list_runs(self) -> list[dict[str, Any]]:
        print("[FlowGuard][Service] list_runs called")
        return list_runs(self.data_dir)

    def get_run(self, run_id: str) -> dict[str, Any]:
        print(f"[FlowGuard][Service] get_run run_id={run_id}")
        payload = read_run(self.data_dir, run_id)
        if payload is None:
            raise FileNotFoundError(f"Run not found: {run_id}")
        return payload

    def delete_run(self, run_id: str) -> None:
        print(f"[FlowGuard][Service] delete_run run_id={run_id}")
        self._artifact_cache.pop(run_id, None)
        delete_run(self.data_dir, run_id)

    def _load_artifact(self, run_id: str) -> dict[str, Any]:
        print(f"[FlowGuard][Service] _load_artifact run_id={run_id}")
        if run_id in self._artifact_cache:
            return self._artifact_cache[run_id]
        artifact = load_model_artifact(self.data_dir, run_id)
        if artifact is None:
            raise ValueError("No trained model is available for this run. Train the run first.")
        self._artifact_cache[run_id] = artifact
        return artifact

    def _serialize_training_review_records(self, frame: pd.DataFrame, limit: int = 50) -> list[dict[str, Any]]:
        if frame.empty:
            return []
        preview = frame.head(limit).copy()
        for column in preview.columns:
            if pd.api.types.is_datetime64_any_dtype(preview[column]):
                preview[column] = preview[column].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        preview = preview.replace({np.nan: None})
        return preview.to_dict(orient="records")

    def build_training_review(self, scored_training_frame: pd.DataFrame) -> dict[str, Any]:
        print("[FlowGuard][Service] build_training_review started")
        frame = scored_training_frame.copy()

        if frame.empty:
            payload = {
                "generated_at": utc_now(),
                "summary": {"rows": 0, "groups": 0},
                "items": [],
            }
            return payload

        for column in [
            "event_type",
            "route_code",
            "location",
            "case_id",
            "entity_id",
            "timestamp",
            "risk_score",
            "anomaly_score",
            "reason_summary",
            "confidence_level",
            "anomaly_type",
        ]:
            if column not in frame.columns:
                frame[column] = ""

        frame["event_type"] = frame["event_type"].fillna("unknown").astype(str)
        frame["route_code"] = frame["route_code"].fillna("unknown").astype(str)
        frame["location"] = frame["location"].fillna("unknown").astype(str)
        frame["peer_group"] = frame["event_type"] + " | " + frame["route_code"] + " | " + frame["location"]
        frame["risk_score"] = pd.to_numeric(frame["risk_score"], errors="coerce").fillna(0.0)
        frame["anomaly_score"] = pd.to_numeric(frame["anomaly_score"], errors="coerce").fillna(0.0)

        group_stats = (
            frame.groupby("peer_group", dropna=False)
            .agg(
                peer_count=("peer_group", "size"),
                peer_mean_risk=("risk_score", "mean"),
                peer_median_risk=("risk_score", "median"),
                peer_std_risk=("risk_score", "std"),
                peer_max_risk=("risk_score", "max"),
            )
            .reset_index()
        )

        frame = frame.merge(group_stats, on="peer_group", how="left")
        frame["peer_std_risk"] = frame["peer_std_risk"].fillna(0.0)
        frame["risk_gap_to_peer_mean"] = frame["risk_score"] - frame["peer_mean_risk"]
        frame["risk_gap_to_peer_median"] = frame["risk_score"] - frame["peer_median_risk"]
        frame["peer_zscore"] = np.where(
            frame["peer_std_risk"] > 1e-9,
            frame["risk_gap_to_peer_mean"] / frame["peer_std_risk"],
            0.0,
        )

        review = frame[
            (frame["peer_count"] >= 8)
            & (
                (frame["risk_score"] >= 0.55)
                | (frame["peer_zscore"] >= 2.0)
                | (frame["risk_gap_to_peer_median"] >= 0.25)
            )
        ].copy()

        review = review.sort_values(
            ["risk_score", "peer_zscore", "risk_gap_to_peer_median"],
            ascending=[False, False, False],
        )

        columns = [
            "case_id",
            "entity_id",
            "timestamp",
            "event_type",
            "route_code",
            "location",
            "risk_score",
            "anomaly_score",
            "anomaly_type",
            "confidence_level",
            "reason_summary",
            "peer_group",
            "peer_count",
            "peer_mean_risk",
            "peer_median_risk",
            "peer_std_risk",
            "peer_zscore",
            "risk_gap_to_peer_mean",
            "risk_gap_to_peer_median",
        ]
        review = review[columns].head(100).reset_index(drop=True)

        payload = {
            "generated_at": utc_now(),
            "summary": {
                "rows": int(len(scored_training_frame)),
                "groups": int(group_stats["peer_group"].nunique()),
                "candidate_count": int(len(review)),
            },
            "items": self._serialize_training_review_records(review, limit=100),
        }
        print(f"[FlowGuard][Service] build_training_review completed candidate_count={len(review)}")
        return payload

    def train(
        self,
        run_id: str,
        frame: pd.DataFrame,
        contamination: float = DEFAULT_CONTAMINATION,
        original_filename: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] train started run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] incoming rows={len(frame)} cols={len(frame.columns)}")
        print(f"[FlowGuard][Service] contamination={contamination}")

        run_payload = self.get_run(run_id)

        if raw_bytes is not None:
            saved_input = save_uploaded_input(self.data_dir, run_id, "training", original_filename or "training.csv", raw_bytes)
            run_payload["latest_training_file"] = saved_input.name

        artifact, response, scored_training_frame = train_model_from_frame(frame, contamination)
        model_path = save_model_artifact(self.data_dir, run_id, artifact)
        output_path = save_scored_output(self.data_dir, run_id, scored_training_frame, prefix="training_scored")
        training_review = self.build_training_review(scored_training_frame)
        save_training_review(self.data_dir, run_id, training_review)

        self._artifact_cache[run_id] = artifact

        run_payload["model_ready"] = True
        run_payload["last_trained_at"] = artifact.get("metadata", {}).get("trained_at")
        run_payload["latest_output_file"] = output_path.name
        run_payload["metadata"] = artifact.get("metadata", {})
        save_run(self.data_dir, run_id, run_payload)

        print(f"[FlowGuard][Service] model_path={model_path}")
        print(f"[FlowGuard][Service] output_path={output_path}")
        print(f"[FlowGuard][Service] metadata={json.dumps(artifact.get('metadata', {}), default=str)}")
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] train completed run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")

        return {
            **response,
            "run": self.get_run(run_id),
            "training_review": training_review,
        }

    def score_dataframe(
        self,
        run_id: str,
        frame: pd.DataFrame,
        original_filename: str | None = None,
        raw_bytes: bytes | None = None,
    ) -> tuple[dict[str, Any], pd.DataFrame, Path]:
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] score_dataframe started run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")

        run_payload = self.get_run(run_id)
        artifact = self._load_artifact(run_id)

        if raw_bytes is not None:
            saved_input = save_uploaded_input(self.data_dir, run_id, "scoring", original_filename or "scoring.csv", raw_bytes)
            run_payload["latest_scoring_file"] = saved_input.name

        summary, scored = score_frame(frame, artifact)
        output_path = save_scored_output(self.data_dir, run_id, scored, prefix="scoring_result")

        run_payload["last_scored_at"] = utc_now()
        run_payload["latest_output_file"] = output_path.name
        save_run(self.data_dir, run_id, run_payload)

        print(f"[FlowGuard][Service] score summary={json.dumps(summary, default=str)}")
        print(f"[FlowGuard][Service] output_path={output_path}")
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] score_dataframe completed run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")
        return summary, scored, output_path

    def score_record(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] score_record started run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")
        artifact = self._load_artifact(run_id)
        record = payload.get("record", payload)
        print(f"[FlowGuard][Service] record_keys={list(record.keys())}")
        result = score_single_record(record, artifact)
        print(f"[FlowGuard][Service] record result={json.dumps(result, default=str)}")
        print("[FlowGuard][Service] ==================================================")
        print(f"[FlowGuard][Service] score_record completed run_id={run_id}")
        print("[FlowGuard][Service] ==================================================")
        return result

    def latest_output(self, run_id: str) -> Path | None:
        print(f"[FlowGuard][Service] latest_output run_id={run_id}")
        return latest_output_file(self.data_dir, run_id)

    def get_training_review(self, run_id: str) -> dict[str, Any]:
        print(f"[FlowGuard][Service] get_training_review run_id={run_id}")
        self.get_run(run_id)
        return load_training_review(self.data_dir, run_id)

    def get_labels(self, run_id: str) -> dict[str, Any]:
        print(f"[FlowGuard][Service] get_labels run_id={run_id}")
        self.get_run(run_id)
        frame = load_labels(self.data_dir, run_id)
        counts = frame["label"].value_counts().to_dict() if not frame.empty and "label" in frame.columns else {}
        return {
            "run_id": run_id,
            "count": int(len(frame)),
            "label_counts": {str(key): int(value) for key, value in counts.items()},
            "items": frame.replace({np.nan: None}).to_dict(orient="records"),
        }

    def add_label(self, run_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        print(f"[FlowGuard][Service] add_label run_id={run_id}")
        run_payload = self.get_run(run_id)
        row = save_label(self.data_dir, run_id, payload)
        labels = load_labels(self.data_dir, run_id)
        run_payload["feedback_count"] = int(len(labels))
        save_run(self.data_dir, run_id, run_payload)
        return {
            "message": "Feedback label saved successfully",
            "item": row,
            "run": self.get_run(run_id),
        }