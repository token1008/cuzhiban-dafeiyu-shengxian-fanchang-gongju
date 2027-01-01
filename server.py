"""FastAPI server for 粗制版大肥鱼声线翻唱工具."""
from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pipeline

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"
OUTPUT_ROOT = pipeline.OUTPUT_ROOT
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".aac", ".webm", ".mp4", ".opus"}
JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")

app = FastAPI(title="粗制版大肥鱼声线翻唱工具")
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
# 推理（分离 / 换声 / 混响）逐任务串行，避免多个任务同时抢核显与内存
_PIPELINE_LOCK = threading.Lock()


@app.on_event("startup")
def _startup():
    threading.Thread(target=pipeline.warmup, daemon=True).start()


def _snapshot(job_id: str) -> dict | None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return None
        return {k: (v if k != "result" else v) for k, v in job.items()}


def _worker(job_id: str, input_path: Path, options: dict) -> None:
    def progress(stage: str, message: str, pct: int) -> None:
        with JOBS_LOCK:
            if job_id in JOBS:
                JOBS[job_id].update(stage=stage, message=message, progress=pct)

    with _PIPELINE_LOCK:
        with JOBS_LOCK:
            JOBS[job_id].update(status="running", stage="load", message="加载模型…", progress=4)
        try:
            result = pipeline.run_pipeline(job_id, input_path, options, progress)
            with JOBS_LOCK:
                JOBS[job_id].update(status="done", stage="done", message="完成", progress=100,
                                    result=result, finished=time.time())
        except Exception as exc:  # keep the message short for the UI
            with JOBS_LOCK:
                JOBS[job_id].update(status="error", stage="error", message=str(exc)[:300],
                                    error=str(exc)[:500], finished=time.time())
    pipeline.release_memory()


@app.get("/api/health")
def health():
    return {"engine": pipeline.engine_status(), "ok": True}


@app.get("/api/presets")
def presets():
    return {
        "presets": [
            {"id": k, "label": v["label"], "wet": v["wet"], "rt60": v["rt60"], "desc": v["desc"]}
            for k, v in pipeline.REVERB_PRESETS.items()
        ],
        "max_seconds": pipeline.MAX_SECONDS,
        "max_mb": pipeline.MAX_BYTES // (1024 * 1024),
    }


@app.get("/api/models")
def models():
    return {
        "models": [
            {"id": k, "label": v["label"], "short": v["short"], "desc": v["desc"],
             "index_rate": v["index_rate"], "protect": v["protect"]}
            for k, v in pipeline.MODELS.items()
        ],
        "default": pipeline.DEFAULT_MODEL,
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    preset: str = Form("plate"),
    wet: float | None = Form(None),
    cleanup: bool = Form(True),
    keep_bgm: bool = Form(True),
    model: str = Form(pipeline.DEFAULT_MODEL),
    pitch: int = Form(0),
    index_rate: float | None = Form(None),
    protect: float | None = Form(None),
):
    name = (file.filename or "").lower()
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext not in ALLOWED_EXT:
        raise HTTPException(status_code=400, detail="不支持的音频格式")
    if preset not in pipeline.REVERB_PRESETS:
        raise HTTPException(status_code=400, detail="未知的混响预设")
    if model not in pipeline.MODELS:
        raise HTTPException(status_code=400, detail="未知的声线模型")
    model_conf = pipeline.MODELS[model]

    job_id = uuid.uuid4().hex[:12]
    jd = pipeline.new_job_dir(job_id)
    upload_path = jd / f"upload{ext}"

    total = 0
    try:
        with upload_path.open("wb") as fh:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > pipeline.MAX_BYTES:
                    raise HTTPException(status_code=413, detail="文件过大（上限 60 MB）")
                fh.write(chunk)
    except HTTPException:
        upload_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total == 0:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="空文件")

    options = {
        "preset": preset,
        "wet": (pipeline.REVERB_PRESETS[preset]["wet"] if wet is None else wet),
        "cleanup": cleanup,
        "keep_bgm": keep_bgm,
        "model_id": model,
        "pitch": max(-12, min(12, int(pitch))),
        "index_rate": max(0.0, min(1.0, float(
            model_conf["index_rate"] if index_rate is None else index_rate))),
        "protect": max(0.0, min(1.0, float(
            model_conf["protect"] if protect is None else protect))),
    }
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "stage": "queued",
                        "message": "排队中…", "progress": 2,
                        "created": time.time(), "result": None}
    threading.Thread(target=_worker, args=(job_id, upload_path, options), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if not JOB_ID_RE.match(job_id):
        raise HTTPException(status_code=404, detail="任务不存在")
    job = _snapshot(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在")
    return job


app.mount("/outputs", StaticFiles(directory=str(OUTPUT_ROOT)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC / "index.html"))


if __name__ == "__main__":
    import threading
    import webbrowser

    import uvicorn

    threading.Timer(1.6, lambda: webbrowser.open("http://127.0.0.1:8765")).start()
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="info")
