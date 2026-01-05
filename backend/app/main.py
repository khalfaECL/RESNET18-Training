from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import torch

from .model_registry import (
    SAMPLES_DIR,
    get_model,
    list_models,
    load_labels,
    predict_topk,
)

app = FastAPI(title="TD2 Image Classifier API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

if SAMPLES_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(SAMPLES_DIR)), name="static")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def models():
    return {"models": list_models()}


@app.get("/samples")
def samples():
    if not SAMPLES_DIR.exists():
        return {"samples": []}

    entries = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file():
            entries.append(
                {
                    "name": path.name,
                    "url": f"/static/{path.name}",
                }
            )
    return {"samples": entries}


def validate_model(model_id: str):
    model_spec = get_model(model_id)
    if model_spec is None:
        raise HTTPException(status_code=404, detail=f"Unknown model_id: {model_id}")
    if not model_spec.available:
        raise HTTPException(status_code=503, detail=model_spec.unavailable_reason)
    return model_spec


@app.post("/predict")
async def predict(model_id: str, file: UploadFile = File(...), top_k: int = 5):
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")

    model_spec = validate_model(model_id)

    image_bytes = await file.read()
    labels = load_labels(model_spec)

    with torch.no_grad():
        output, elapsed_ms = predict_topk(model_spec, image_bytes, top_k=top_k)

    return JSONResponse(
        {
            "model_id": model_spec.model_id,
            "model_name": model_spec.name,
            "task": model_spec.task,
            "top_k": output,
            "inference_ms": elapsed_ms,
            "labels_count": len(labels),
            "quantized": model_spec.quantized,
            "size_mb": model_spec.size_mb,
        }
    )


@app.post("/predict/sample")
def predict_sample(model_id: str, sample: str, top_k: int = 5):
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10")

    model_spec = validate_model(model_id)

    sample_path = SAMPLES_DIR / sample
    if not sample_path.exists():
        raise HTTPException(status_code=404, detail="Sample not found")

    image_bytes = sample_path.read_bytes()
    labels = load_labels(model_spec)

    with torch.no_grad():
        output, elapsed_ms = predict_topk(model_spec, image_bytes, top_k=top_k)

    return JSONResponse(
        {
            "model_id": model_spec.model_id,
            "model_name": model_spec.name,
            "task": model_spec.task,
            "top_k": output,
            "inference_ms": elapsed_ms,
            "labels_count": len(labels),
            "quantized": model_spec.quantized,
            "size_mb": model_spec.size_mb,
        }
    )
