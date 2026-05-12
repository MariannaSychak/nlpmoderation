from __future__ import annotations

import os

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.routes.http import router as http_router
from backend.app.routes.ws import router as ws_router
from backend.app.services.bootstrap import bootstrap_services


def create_app() -> FastAPI:
    app = FastAPI(title="Automated NLP-Based Moderation (Text + Voice)")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    bootstrap_services(app)
    app.include_router(http_router)
    app.include_router(ws_router)
    return app


app = create_app()

