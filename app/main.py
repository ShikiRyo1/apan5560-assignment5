"""Serve the QA baseline and its RL-post-trained policy with real model inference."""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.schemas import GenerationRequest, GenerationResponse
from app.service import InferenceService


@asynccontextmanager
async def lifespan(application: FastAPI):
    # Startup fails if a required model or adapter is absent or fails integrity checks.
    application.state.service = InferenceService()
    yield
    del application.state.service


app = FastAPI(
    title="Assignment 5: RL Post-Training for Response Format",
    description="Module 9 GPT-2 QA baseline plus a policy updated with reinforcement learning.",
    version="5.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Omit raw input/context: even a rejected NaN/Infinity must produce valid JSON.
    details = [{"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
               for error in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/", tags=["Status"])
def root():
    return {"assignment": 5, "documentation": "/docs", "models": "/models",
            "qa_baseline": "/generate_with_llm", "rl_policy": "/generate_with_rl"}


@app.get("/health", tags=["Status"])
def health(request: Request):
    service = request.app.state.service
    return {"status": "ok", "device": "cpu", "models_loaded": service.loaded_model_names}


@app.get("/models", tags=["Provenance"])
def models(request: Request):
    return request.app.state.service.metadata


def generate(request: Request, body: GenerationRequest, stage: str):
    try:
        return request.app.state.service.generate(stage=stage, **body.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/generate_with_llm", response_model=GenerationResponse, tags=["Model inference"])
def generate_with_llm(request: Request, body: GenerationRequest):
    """Generate from the Module 9 QA baseline, before format-reward RL updates."""
    return generate(request, body, "sft")


@app.post("/generate_with_rl", response_model=GenerationResponse, tags=["Model inference"])
def generate_with_rl(request: Request, body: GenerationRequest):
    """Generate raw model tokens from the RL policy; no format wrapper or repair."""
    return generate(request, body, "rl")
