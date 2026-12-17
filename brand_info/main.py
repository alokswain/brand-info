import logging

import httpx
from fastapi import FastAPI, HTTPException
from langchain.agents.structured_output import StructuredOutputError
from langgraph.errors import GraphRecursionError
from openai import OpenAIError
from pydantic import ValidationError

from brand_agent.models import BrandProfile, BrandRequest
from brand_agent.research import (
    BrandNotFound,
    ResearchError,
    Settings,
    WikipediaError,
    research_brand,
)

logger = logging.getLogger(__name__)
app = FastAPI(title="Wikipedia Brand Agent", version="0.1.0")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/brands/research", response_model=BrandProfile)
async def research(request: BrandRequest) -> BrandProfile:
    try:
        settings = Settings.from_env()
    except ValueError as exc:
        logger.error("Brand agent configuration is incomplete")
        raise HTTPException(503, str(exc)) from exc
    try:
        return await research_brand(request.brand, settings)
    except BrandNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except (TimeoutError, httpx.TimeoutException) as exc:
        logger.warning("Brand research timed out")
        raise HTTPException(504, "Brand research timed out; try again later") from exc
    except (
        httpx.HTTPError,
        WikipediaError,
        ResearchError,
        OpenAIError,
        GraphRecursionError,
        StructuredOutputError,
        ValidationError,
    ) as exc:
        logger.warning("Brand research failed: %s", type(exc).__name__)
        raise HTTPException(
            502, "Wikipedia or OpenAI research failed; no verified profile is available"
        ) from exc
