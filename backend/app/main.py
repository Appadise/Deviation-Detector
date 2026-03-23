from __future__ import annotations

import io
import json
import traceback
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import APP_TITLE, APP_VERSION, DEFAULT_CONTAMINATION
from .data_contract import schema_payload
from .model_service import FlowGuardModelService

print("[FlowGuard] app.main import started")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_BACKEND_DIR = BASE_DIR.parent
PROJECT_ROOT_DIR = PROJECT_BACKEND_DIR.parent
FRONTEND_DIST_DIR = PROJECT_ROOT_DIR / "frontend" / "dist"
DATA_DIR = BASE_DIR / "data"

print(f"[FlowGuard] BASE_DIR={BASE_DIR}")
print(f"[FlowGuard] PROJECT_BACKEND_DIR={PROJECT_BACKEND_DIR}")
print(f"[FlowGuard] PROJECT_ROOT_DIR={PROJECT_ROOT_DIR}")
print(f"[FlowGuard] FRONTEND_DIST_DIR={FRONTEND_DIST_DIR}")
print(f"[FlowGuard] DATA_DIR={DATA_DIR}")

DATA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title=APP_TITLE, version=APP_VERSION)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = FlowGuardModelService(data_dir=DATA_DIR)


class CreateRunPayload(BaseModel):
    name: str | None = None


class LabelPayload(BaseModel):
    case_id: str | None = None
    entity_id: str | None = None
    timestamp: str | None = None
    event_type: str | None = None
    label: str
    note: str | None = None


def summarize_dataframe(name: str, df: pd.DataFrame) -> None:
    print(f"[FlowGuard] {name} rows={len(df)} cols={len(df.columns)}")
    print(f"[FlowGuard] {name} columns={list(df.columns)}")
    null_counts = {column: int(value) for column, value in df.isna().sum().to_dict().items() if int(value) > 0}
    print(f"[FlowGuard] {name} null_counts={json.dumps(null_counts)}")
    try:
        preview = df.head(5).copy()
        preview = preview.astype(object).where(pd.notnull(preview), None)
        print(f"[FlowGuard] {name} preview={json.dumps(preview.to_dict(orient='records'), default=str)}")
    except Exception as exc:
        print(f"[FlowGuard] {name} preview serialization failed={str(exc)}")


@app.on_event("startup")
def on_startup() -> None:
    print("[FlowGuard] startup completed")
    print(f"[FlowGuard] frontend_dist_exists={FRONTEND_DIST_DIR.exists()}")


@app.get("/api/v1/health")
def health() -> dict:
    runs = service.list_runs()
    payload = {
        "status": "ok",
        "title": APP_TITLE,
        "version": APP_VERSION,
        "model_ready": any(bool(run.get("model_ready")) for run in runs),
        "runs_count": len(runs),
        "frontend_dist_exists": FRONTEND_DIST_DIR.exists(),
    }
    print(f"[FlowGuard] /api/v1/health -> {json.dumps(payload)}")
    return payload


@app.get("/api/v1/schema")
def get_schema() -> dict:
    payload = {
        "schema": schema_payload(),
        "model_metadata": {},
    }
    print("[FlowGuard] /api/v1/schema -> delivered")
    return payload


@app.get("/api/v1/runs")
def get_runs() -> dict:
    payload = {"runs": service.list_runs()}
    print(f"[FlowGuard] /api/v1/runs -> count={len(payload['runs'])}")
    return payload


@app.post("/api/v1/runs")
def create_run(payload: CreateRunPayload) -> dict:
    print(f"[FlowGuard] /api/v1/runs POST name={payload.name}")
    run = service.create_run(payload.name)
    return {"message": "Run created successfully", "run": run}


@app.get("/api/v1/runs/{run_id}")
def get_run(run_id: str) -> dict:
    try:
        run = service.get_run(run_id)
        return {"run": run}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")


@app.delete("/api/v1/runs/{run_id}")
def delete_run(run_id: str) -> dict:
    try:
        service.delete_run(run_id)
        return {"message": "Run deleted successfully", "run_id": run_id}
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")


@app.get("/api/v1/runs/{run_id}/status")
def get_run_status(run_id: str) -> dict:
    try:
        run = service.get_run(run_id)
        metadata = run.get("metadata", {})
        return {
            "model_ready": bool(run.get("model_ready", False)),
            "message": "Model is ready" if run.get("model_ready", False) else "No trained model available",
            "metadata": metadata,
            "run": run,
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")


@app.post("/api/v1/runs/{run_id}/train")
async def train_run(
    run_id: str,
    file: UploadFile = File(...),
    contamination: float = Form(DEFAULT_CONTAMINATION),
) -> JSONResponse:
    print("[FlowGuard] ==================================================")
    print(f"[FlowGuard] /api/v1/runs/{run_id}/train called")
    print("[FlowGuard] ==================================================")
    try:
        raw = await file.read()
        if len(raw) == 0:
            raise HTTPException(status_code=400, detail="Uploaded training CSV is empty")
        df = pd.read_csv(io.BytesIO(raw))
        summarize_dataframe("train_dataframe", df)
        result = service.train(
            run_id=run_id,
            frame=df,
            contamination=contamination,
            original_filename=file.filename,
            raw_bytes=raw,
        )
        return JSONResponse(content=result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except HTTPException:
        raise
    except Exception as exc:
        print("[FlowGuard] train failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Training failed: {str(exc)}")


@app.get("/api/v1/runs/{run_id}/training-review")
def get_training_review(run_id: str) -> JSONResponse:
    try:
        payload = service.get_training_review(run_id)
        return JSONResponse(content=payload)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except Exception as exc:
        print("[FlowGuard] training-review failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Training review failed: {str(exc)}")


@app.get("/api/v1/runs/{run_id}/labels")
def get_labels(run_id: str) -> JSONResponse:
    try:
        payload = service.get_labels(run_id)
        return JSONResponse(content=payload)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except Exception as exc:
        print("[FlowGuard] get labels failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Label retrieval failed: {str(exc)}")


@app.post("/api/v1/runs/{run_id}/labels")
def add_label(run_id: str, payload: LabelPayload) -> JSONResponse:
    try:
        result = service.add_label(run_id, payload.model_dump())
        return JSONResponse(content=result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except Exception as exc:
        print("[FlowGuard] add label failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Label save failed: {str(exc)}")


@app.post("/api/v1/runs/{run_id}/score")
async def score_run(run_id: str, file: UploadFile = File(...)) -> JSONResponse:
    print("[FlowGuard] ==================================================")
    print(f"[FlowGuard] /api/v1/runs/{run_id}/score called")
    print("[FlowGuard] ==================================================")
    try:
        raw = await file.read()
        if len(raw) == 0:
            raise HTTPException(status_code=400, detail="Uploaded scoring CSV is empty")
        df = pd.read_csv(io.BytesIO(raw))
        summarize_dataframe("score_dataframe", df)
        summary, scored, output_path = service.score_dataframe(
            run_id=run_id,
            frame=df,
            original_filename=file.filename,
            raw_bytes=raw,
        )
        summarize_dataframe("scored_dataframe", scored)
        response = {
            **summary,
            "download_url": f"/api/v1/runs/{run_id}/download/latest",
            "output_file": output_path.name,
            "run": service.get_run(run_id),
        }
        return JSONResponse(content=response)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except HTTPException:
        raise
    except Exception as exc:
        print("[FlowGuard] score failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"CSV scoring failed: {str(exc)}")


@app.post("/api/v1/runs/{run_id}/score-record")
@app.post("/api/v1/runs/{run_id}/score/record")
async def score_record(run_id: str, payload: dict) -> JSONResponse:
    print("[FlowGuard] ==================================================")
    print(f"[FlowGuard] /api/v1/runs/{run_id}/score-record called")
    print("[FlowGuard] ==================================================")
    try:
        result = service.score_record(run_id, payload)
        return JSONResponse(content=result)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")
    except Exception as exc:
        print("[FlowGuard] score-record failed")
        print(str(exc))
        print(traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"Record scoring failed: {str(exc)}")


@app.get("/api/v1/runs/{run_id}/download/latest")
def download_latest(run_id: str):
    try:
        file_path = service.latest_output(run_id)
        if file_path is None or not file_path.exists():
            raise HTTPException(status_code=404, detail="No scored output file available")
        return FileResponse(file_path, filename=file_path.name, media_type="text/csv")
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Run not found")


if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/")
    def frontend_index():
        index_file = FRONTEND_DIST_DIR / "index.html"
        if not index_file.exists():
            return JSONResponse({"detail": "Frontend build missing"}, status_code=404)
        return FileResponse(index_file)

    @app.get("/{full_path:path}")
    def frontend_fallback(full_path: str):
        target = FRONTEND_DIST_DIR / full_path
        if target.exists() and target.is_file():
            return FileResponse(target)
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.exists():
            return FileResponse(index_file)
        return JSONResponse({"detail": "Not found"}, status_code=404)
else:
    @app.get("/")
    def root_missing_frontend():
        return JSONResponse(
            {
                "detail": "Frontend build missing",
                "frontend_dist_dir": str(FRONTEND_DIST_DIR),
                "health_endpoint": "/api/v1/health",
            },
            status_code=404,
        )