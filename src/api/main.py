"""LeafLens REST API + web app.

Run:  python -m src.api.main          opens http://127.0.0.1:8000 when it is ready
      python -m src.api.main --demo   force demo mode

Endpoints:
  POST /predict   image file -> top-3 species with confidence
  POST /explain   image file -> heatmap of what the model looked at
  POST /to-jpg    iPhone (HEIC) photo -> JPG that every browser can show
  GET  /classes   all species with care info
  GET  /metrics   latest evaluation results
  GET  /health    model status and demo-mode flag
"""

from __future__ import annotations

import json
import logging
import os
import socket
import threading
import time
import urllib.request
import webbrowser
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.api.schemas import ClassesResponse, ExplainResponse, Guess, HealthResponse, PredictResponse, Species
from src.config import PROJECT_ROOT, get_config, get_paths
from src.data.plant_info import get_info, load_plant_info, pretty_name
from src.data.preprocess import InvalidImageError, decode_image, encode_jpg, image_detail
from src.models.predictor import BasePredictor, is_confident, load_predictor, rank_top_k

log = logging.getLogger("api")
NOT_SURE_MESSAGE = "Hmm, I'm not sure. Try a clearer photo with the whole plant in view."
BLANK_MESSAGE = "This photo looks blank or very dark. Try again in good light with the plant in view."


# ------------------------------------------------------------- app state --
class State:
    """The loaded predictor (created once, on first use or at startup)."""

    predictor: BasePredictor | None = None
    reason: str = ""


STATE = State()


def get_predictor() -> BasePredictor:
    """FastAPI dependency. Tests replace this with a fake predictor."""
    if STATE.predictor is None:
        STATE.predictor, STATE.reason = load_predictor(get_config())
        log.info(STATE.reason)
    return STATE.predictor


def plant_info() -> dict[str, dict[str, Any]]:
    """Read plant_info.json fresh each time so edits show without a restart."""
    return load_plant_info(get_paths().plant_info)


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor = get_predictor()
    predictor.warmup()  # first request is then as fast as the rest
    yield


app = FastAPI(title="LeafLens API", version="1.0", lifespan=lifespan)


@app.middleware("http")
async def no_stale_front_end(request: Request, call_next):
    """Make browsers re-check HTML/JS/CSS so an updated app never mixes old and new files."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.endswith((".html", ".js", ".css")):
        response.headers["Cache-Control"] = "no-cache"
    return response


@app.exception_handler(Exception)
async def unexpected_error(_: Request, error: Exception) -> JSONResponse:
    log.exception("Unexpected error")
    return JSONResponse(status_code=500, content={"detail": f"Something went wrong on our side: {error}"})


# -------------------------------------------------------------- endpoints --
def to_guess(label: str, confidence: float, info: dict[str, dict[str, Any]]) -> Guess:
    display = info.get(label, {}).get("display_name") or pretty_name(label)
    return Guess(label=label, display_name=display, confidence=round(confidence, 4))


async def read_photo(file: UploadFile) -> np.ndarray:
    """Read an uploaded photo as RGB, with a friendly error if it is too big or broken."""
    limit_mb = get_config()["api"]["max_upload_mb"]
    max_bytes = int(limit_mb) * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"The photo is too large. Please use one under {limit_mb} MB.")
    try:
        return await run_in_threadpool(decode_image, data)
    except InvalidImageError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(..., description="A plant photo (JPG, PNG or WEBP)"),
    predictor: BasePredictor = Depends(get_predictor),
) -> PredictResponse:
    """Identify the plant in one photo."""
    config = get_config()["api"]
    image = await read_photo(file)

    started = time.perf_counter()
    raw = await run_in_threadpool(predictor.predict_probs, image)  # keep the server responsive
    probs = np.asarray(raw, dtype=np.float64)
    top = rank_top_k(probs, predictor.class_names, int(config["top_k"]))
    latency_ms = (time.perf_counter() - started) * 1000

    threshold = float(config["confidence_threshold"])
    info = plant_info()
    guesses = [to_guess(g.label, g.confidence, info) for g in top]
    blank = image_detail(image) < float(config.get("min_image_detail", 0))
    confident = is_confident(top[0], threshold) and not blank
    message = f"This looks like {guesses[0].display_name}." if confident else (BLANK_MESSAGE if blank else NOT_SURE_MESSAGE)
    return PredictResponse(
        status="ok" if confident else "not_sure",
        message=message,
        species=guesses[0] if confident else None,
        guesses=guesses,
        info=get_info(info, top[0].label) if confident else None,
        threshold=threshold,
        demo=predictor.demo,
        backend=predictor.backend,
        latency_ms=round(latency_ms, 1),
    )


@app.post("/explain", response_model=ExplainResponse)
async def explain(
    file: UploadFile = File(..., description="The same photo that was identified"),
    label: str = Form(..., description="Species to explain, e.g. rain_lily"),
    predictor: BasePredictor = Depends(get_predictor),
) -> ExplainResponse:
    """Show which parts of the photo made the model choose this species."""
    if label not in predictor.class_names:
        raise HTTPException(404, "That species is not in the model.")
    image = await read_photo(file)
    heatmap = await run_in_threadpool(predictor.explain, image, predictor.class_names.index(label))
    return ExplainResponse(
        available=heatmap is not None,
        label=label,
        display_name=get_info(plant_info(), label)["display_name"],
        heatmap=[] if heatmap is None else np.round(heatmap.astype(float), 3).tolist(),
    )


@app.post("/to-jpg")
async def to_jpg(file: UploadFile = File(..., description="An iPhone (HEIC) photo")) -> Response:
    """Convert a photo to JPG, because most browsers cannot display HEIC."""
    image = await read_photo(file)
    return Response(await run_in_threadpool(encode_jpg, image), media_type="image/jpeg")


@app.get("/classes", response_model=ClassesResponse)
def classes(predictor: BasePredictor = Depends(get_predictor)) -> ClassesResponse:
    """Every species the model knows, with care info."""
    info = plant_info()
    species = [
        Species(label=label, display_name=get_info(info, label)["display_name"], info=get_info(info, label))
        for label in predictor.class_names
    ]
    return ClassesResponse(count=len(species), demo=predictor.demo, species=species)


def demo_metrics(class_names: list[str]) -> dict[str, Any]:
    """Made-up example metrics so the Insights page can be previewed."""
    rng = np.random.default_rng(7)
    n = len(class_names)
    matrix = rng.integers(0, 3, size=(n, n))
    np.fill_diagonal(matrix, rng.integers(14, 25, size=n))
    support = matrix.sum(axis=1)
    recall = np.diag(matrix) / support
    precision = np.diag(matrix) / np.maximum(matrix.sum(axis=0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {
        "demo": True,
        "model": "demo",
        "accuracy": float(np.trace(matrix) / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "top3_accuracy": None,
        "num_test_images": int(matrix.sum()),
        "class_names": class_names,
        "per_class": [
            {
                "label": name,
                "display_name": pretty_name(name),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(class_names)
        ],
        "confusion_matrix": matrix.tolist(),
        "images": [],
    }


@app.get("/metrics")
def metrics(predictor: BasePredictor = Depends(get_predictor)) -> dict[str, Any]:
    """Latest evaluation results (sample numbers in demo mode)."""
    path = get_paths().reports_dir / "metrics.json"
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        data["available"] = True
        return data
    if predictor.demo:
        return {**demo_metrics(predictor.class_names), "available": True}
    return {"available": False, "demo": False, "message": "No evaluation yet. Run: python -m src.evaluate"}


@app.get("/health", response_model=HealthResponse)
def health(predictor: BasePredictor = Depends(get_predictor)) -> HealthResponse:
    """Is a real model loaded, or is the app in demo mode?"""
    return HealthResponse(
        status="ok",
        model_loaded=not predictor.demo,
        backend=predictor.backend,
        demo_mode=predictor.demo,
        reason=STATE.reason or "Model provided by the app.",
        num_classes=len(predictor.class_names),
        confidence_threshold=float(get_config()["api"]["confidence_threshold"]),
    )


# ------------------------------------------------- static files (last!) --
_reports = get_paths().reports_dir
_reports.mkdir(parents=True, exist_ok=True)
app.mount("/reports", StaticFiles(directory=_reports), name="reports")
app.mount("/", StaticFiles(directory=PROJECT_ROOT / "static", html=True), name="static")


def is_leaflens_running(url: str) -> bool:
    """True if LeafLens already answers at this address."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as response:
            return "model_loaded" in json.load(response)
    except (OSError, ValueError):
        return False


def is_port_busy(host: str, port: int) -> bool:
    """True if some program is already using the port."""
    with socket.socket() as probe:
        probe.settimeout(1)
        return probe.connect_ex((host, port)) == 0


def open_when_ready(url: str) -> None:
    """Open the browser as soon as the models are loaded (waits up to 15 minutes)."""
    for _ in range(900):
        if is_leaflens_running(url):
            print(f"\n  LeafLens is ready: {url}\n  Keep this window open. Press Ctrl+C to stop.\n", flush=True)
            webbrowser.open(url)
            return
        time.sleep(1)


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Run the LeafLens web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--demo", action="store_true", help="Force demo mode")
    parser.add_argument("--no-browser", action="store_true", help="Do not open the browser")
    args = parser.parse_args()
    if args.demo:
        os.environ["LEAFLENS_DEMO"] = "1"
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    local_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    if is_leaflens_running(f"http://{local_host}:{args.port}"):
        print(f"\n  LeafLens is already running: http://{local_host}:{args.port}\n")
        if not args.no_browser:
            webbrowser.open(f"http://{local_host}:{args.port}")
        return
    while is_port_busy(local_host, args.port):  # another program has it: use the next one
        args.port += 1
    url = f"http://{local_host}:{args.port}"
    print("\n  LeafLens is starting. This takes about 30 seconds.\n  The very first start can take a few minutes. Please wait...\n", flush=True)
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
