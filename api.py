from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.dashboard_service import (
    get_runtime_diagnostics,
    get_warmup_status,
    predict_phishing,
    start_background_warmup,
)

app = FastAPI(
    title="Phishing Detection API",
    version="1.0.0",
    description="Backend API for Android and PC clients.",
)
@app.get("/")
def home():
    return {"message": "Phishing Detection API is running 🚀"}

# CORS (needed for Android / web)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup() -> None:
    start_background_warmup()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "warmup": get_warmup_status(),
        "diagnostics": get_runtime_diagnostics(),
    }


@app.post("/predict")
async def predict(
    url: Optional[str] = Form(default=None),
    image: Optional[UploadFile] = File(default=None),
) -> dict:
    normalized_url = (url or "").strip()

    if not normalized_url and image is None:
        raise HTTPException(
            status_code=400,
            detail="Provide `url`, `image`, or both.",
        )

    image_bytes = await image.read() if image is not None else None

    try:
        result = predict_phishing(
            url=normalized_url or None,
            image_bytes=image_bytes
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {exc}",
        ) from exc

    return asdict(result)