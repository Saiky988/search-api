"""VPS Search Microservice — FastAPI entrypoint."""

from __future__ import annotations

import base64
import logging
import time
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from app import __version__
from app.cache import BoundedTTLCache
from app.config import SETTINGS
from app.schemas import (
    BookSearchRequest,
    BookSearchResponse,
    DeepSearchRequest,
    DeepSearchResponse,
    ExtractRequest,
    ExtractResponse,
    ImageSearchRequest,
    ImageSearchResponse,
    MultiSearchRequest,
    MultiSearchResponse,
    NewsSearchRequest,
    NewsSearchResponse,
    TextSearchRequest,
    TextSearchResponse,
    VideoSearchRequest,
    VideoSearchResponse,
    VisionMode,
    VisionSearchRequest,
    VisionSearchResponse,
    WikiSearchRequest,
    WikiSearchResponse,
)
from app.security import RATE_LIMITER, verify_api_key
from app.services.extractor import extract_url_content
from app.services.vision_search import perform_vision_search
from app.services.web_search import DDGS_PACKAGE, WebSearchService

logging.basicConfig(
    level=getattr(logging, SETTINGS.log_level, logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("vps_search.main")

START_TIME = time.monotonic()
CACHE = BoundedTTLCache(
    max_entries=SETTINGS.cache_max_entries,
    default_ttl_sec=SETTINGS.cache_ttl_sec,
)
WEB_SEARCH = WebSearchService(cache=CACHE)

app = FastAPI(
    title="VPS Search Microservice",
    version=__version__,
    description=(
        "Self-hosted, zero-paid-key web search, news, media, Wikipedia, "
        "RAG deep-search, webpage extraction, and reverse image search API."
    ),
    docs_url="/docs" if SETTINGS.enable_docs else None,
    redoc_url="/redoc" if SETTINGS.enable_docs else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(SETTINGS.cors_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/health", tags=["System"])
async def health() -> dict[str, Any]:
    """Public health check endpoint."""
    return {
        "status": "ok",
        "version": __version__,
        "uptime_sec": round(time.monotonic() - START_TIME, 1),
    }


@app.get("/stats", tags=["System"], dependencies=[Depends(verify_api_key)])
async def stats() -> dict[str, Any]:
    """Authenticated runtime metrics for monitoring."""
    return {
        "ok": True,
        "version": __version__,
        "uptime_sec": round(time.monotonic() - START_TIME, 1),
        "ddgs_package": DDGS_PACKAGE,
        "default_region": SETTINGS.default_region,
        "fallback_region": SETTINGS.fallback_region,
        "proxy_enabled": bool(SETTINGS.upstream_proxy),
        "cache": CACHE.stats(),
        "rate_limiter": RATE_LIMITER.stats(),
    }


@app.post("/cache/clear", tags=["System"], dependencies=[Depends(verify_api_key)])
async def clear_cache() -> dict[str, Any]:
    """Clear the in-memory TTL cache."""
    cleared = CACHE.clear()
    return {"ok": True, "cleared_entries": cleared}


@app.post(
    "/search",
    response_model=TextSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_text(req: TextSearchRequest) -> TextSearchResponse:
    """Real-time web text search (defaults to vn-vi with automatic wt-wt fallback)."""
    return await WEB_SEARCH.search_text(req)


@app.post(
    "/search/news",
    response_model=NewsSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_news(req: NewsSearchRequest) -> NewsSearchResponse:
    """Real-time news search across multiple engines."""
    return await WEB_SEARCH.search_news(req)


@app.post(
    "/search/images",
    response_model=ImageSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_images(req: ImageSearchRequest) -> ImageSearchResponse:
    """Web image search with size, color, layout, and type filters."""
    return await WEB_SEARCH.search_images(req)


@app.post(
    "/search/videos",
    response_model=VideoSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_videos(req: VideoSearchRequest) -> VideoSearchResponse:
    """Web video search with duration and resolution filters."""
    return await WEB_SEARCH.search_videos(req)


@app.post(
    "/search/books",
    response_model=BookSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_books(req: BookSearchRequest) -> BookSearchResponse:
    """Book and document metadata search."""
    return await WEB_SEARCH.search_books(req)


@app.post(
    "/search/wiki",
    response_model=WikiSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_wiki(req: WikiSearchRequest) -> WikiSearchResponse:
    """Wikipedia instant summary lookup (vi with automatic en fallback)."""
    return await WEB_SEARCH.search_wiki(req)


@app.post(
    "/search/multi",
    response_model=MultiSearchResponse,
    tags=["Search"],
    dependencies=[Depends(verify_api_key)],
)
async def search_multi(req: MultiSearchRequest) -> MultiSearchResponse:
    """Federated multi-source search running text, news, images, videos, and wiki concurrently."""
    return await WEB_SEARCH.search_multi(req)


@app.post(
    "/search/deep",
    response_model=DeepSearchResponse,
    tags=["RAG"],
    dependencies=[Depends(verify_api_key)],
)
async def search_deep(req: DeepSearchRequest) -> DeepSearchResponse:
    """RAG-ready deep search: searches web and extracts readable text from top results."""
    return await WEB_SEARCH.search_deep(req)


@app.post(
    "/extract",
    response_model=ExtractResponse,
    tags=["RAG"],
    dependencies=[Depends(verify_api_key)],
)
async def extract_page(req: ExtractRequest) -> ExtractResponse:
    """Extract clean readable text and metadata from any public URL (SSRF-protected)."""
    return await extract_url_content(
        url=req.url,
        cache=CACHE,
        max_chars=req.max_chars,
        include_links=req.include_links,
        use_cache=req.use_cache,
    )


@app.post(
    "/vision-search",
    response_model=VisionSearchResponse,
    tags=["Vision"],
    dependencies=[Depends(verify_api_key)],
)
async def vision_search(req: VisionSearchRequest) -> VisionSearchResponse:
    """Free multi-engine Reverse Image Search (Bing Visual -> Google Lens -> Yandex CBIR, or Trace.moe)."""
    return await perform_vision_search(req)


@app.post(
    "/vision-search/upload",
    response_model=VisionSearchResponse,
    tags=["Vision"],
    dependencies=[Depends(verify_api_key)],
)
async def vision_search_upload(
    file: UploadFile = File(...),
    max_matches: int = Form(default=5, ge=1, le=15),
    mode: VisionMode = Form(default="general"),
) -> VisionSearchResponse:
    """Multipart file upload variant of /vision-search."""
    raw = await file.read(SETTINGS.max_image_bytes + 1)
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw) > SETTINGS.max_image_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds max size of {SETTINGS.max_image_bytes} bytes.",
        )

    req = VisionSearchRequest(
        image_base64=base64.b64encode(raw).decode("ascii"),
        mime_type=file.content_type or "image/jpeg",
        max_matches=max_matches,
        mode=mode,
    )
    return await perform_vision_search(req)


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=SETTINGS.host,
        port=SETTINGS.port,
        log_level=SETTINGS.log_level.lower(),
    )
