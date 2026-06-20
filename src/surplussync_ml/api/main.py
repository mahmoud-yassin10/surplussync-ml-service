from __future__ import annotations

from fastapi import FastAPI, HTTPException

from surplussync_ml.contracts import ForecastFeatures, ForecastResponse, ModelMetadata, WhatIfRequest
from surplussync_ml.features import CATEGORICAL_FEATURES, FEATURE_NAMES
from surplussync_ml.modeling.service import ForecastEngine

app = FastAPI(title="SurplusSync ML Service", version="0.1.0")
engine = ForecastEngine()


@app.get("/health")
def health() -> dict[str, object]:
    return {"status": "ok", "modelLoaded": engine.trained, "service": "surplussync-ml-service"}


@app.get("/v1/model/metadata", response_model=ModelMetadata)
def model_metadata() -> ModelMetadata:
    meta = engine.metadata
    return ModelMetadata(
        modelVersion=str(meta.get("modelVersion", "ssp-forecast-ml-0.1.0")),
        trained=engine.trained,
        metrics={k: float(v) for k, v in dict(meta.get("metrics", {})).items()},
        featureNames=list(meta.get("featureNames", FEATURE_NAMES)),
        categoricalFeatures=list(meta.get("categoricalFeatures", CATEGORICAL_FEATURES)),
        trainingRows=int(meta.get("trainingRows", 0)),
        dataWindow={k: str(v) for k, v in dict(meta.get("dataWindow", {})).items()},
    )


@app.post("/v1/forecast", response_model=ForecastResponse)
def forecast(request: ForecastFeatures) -> ForecastResponse:
    try:
        return engine.predict(request)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/v1/what-if", response_model=ForecastResponse)
def what_if(request: WhatIfRequest) -> ForecastResponse:
    allowed = set(ForecastFeatures.model_fields)
    invalid = set(request.changes) - allowed
    if invalid:
        raise HTTPException(status_code=422, detail=f"Unsupported what-if fields: {sorted(invalid)}")
    simulated = request.base.model_copy(update=request.changes)
    return forecast(simulated)


def run() -> None:
    import uvicorn
    uvicorn.run("surplussync_ml.api.main:app", host="127.0.0.1", port=8000, reload=False)
