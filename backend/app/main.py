"""FastAPI application entrypoint with CORS and artifact warmup."""
from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes import router
from backend.app.services.inference import engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        engine.load()
    except FileNotFoundError:
        pass
    yield


app = FastAPI(
    title="Genovaire / OncoOrigin API",
    version="1.0.0",
    description="Missingness-Aware Cancer Origin, Conformal Uncertainty, Pathway XAI & Clonal Evolution API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
