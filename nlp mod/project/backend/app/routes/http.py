from __future__ import annotations

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

from backend.app.schemas import PredictRequest, PredictResponse, MetricsResponse
from backend.app.services.container import ServiceContainer, get_container

router = APIRouter()


@router.get("/health")
def health() -> dict:
    return {"status": "ok"}


@router.get("/metrics", response_model=MetricsResponse)
def metrics(container: ServiceContainer = Depends(get_container)) -> MetricsResponse:
    return container.metrics_service.get_metrics()


@router.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest, container: ServiceContainer = Depends(get_container)) -> PredictResponse:
    try:
        return container.moderation_service.moderate_text(req.text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.post("/voice", response_model=PredictResponse)
async def voice(
    audio: UploadFile = File(...),
    container: ServiceContainer = Depends(get_container),
) -> PredictResponse:
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    try:
        data = await audio.read()
        return container.moderation_service.moderate_audio_bytes(data, filename=audio.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        # RuntimeError can be either STT failure (422) or missing ML (503).
        msg = str(e)
        if "ML artifacts not found" in msg:
            raise HTTPException(status_code=503, detail=msg) from e
        raise HTTPException(status_code=422, detail=msg) from e

