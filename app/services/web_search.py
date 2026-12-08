"""Multi-engine web search service powered by ddgs + Wikipedia REST API."""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import quote

import httpx

from app.cache import BoundedTTLCache
from app.config import SETTINGS
from app.schemas import (
    BookResultItem,
    BookSearchRequest,
    BookSearchResponse,
    DeepSearchItem,
    DeepSearchRequest,
    DeepSearchResponse,
    ImageResultItem,
    ImageSearchRequest,
    ImageSearchResponse,
    MultiSearchRequest,
    MultiSearchResponse,
    NewsResultItem,
    NewsSearchRequest,
    NewsSearchResponse,
    TextResultItem,
    TextSearchRequest,
    TextSearchResponse,
    VideoResultItem,
    VideoSearchRequest,
    VideoSearchResponse,
    WikiSearchRequest,
    WikiSearchResponse,
    dump_model,
)
from app.services.extractor import extract_url_content

logger = logging.getLogger("vps_search.web")

try:
    from ddgs import DDGS  # type: ignore[import-not-found]
    DDGS_PACKAGE = "ddgs"
except ImportError:
    try:
        from duckduckgo_search import DDGS  # type: ignore[import-not-found]
        DDGS_PACKAGE = "duckduckgo_search"
    except ImportError:
        DDGS = None  # type: ignore[assignment]
        DDGS_PACKAGE = "unavailable"


WIKI_HEADERS = {
    "User-Agent": "VPSSearchAPI/2.0 (https://github.com/nvirya/vps-search-api)",
    "Accept": "application/json",
}


class WebSearchService:
    """Thread-pooled metasearch orchestrator with region fallback and caching."""

    def __init__(self, cache: BoundedTTLCache) -> None:
        self.cache = cache
        self._semaphore = asyncio.Semaphore(SETTINGS.max_concurrent_upstream)

    @staticmethod
    def _build_ddgs() -> Any:
        if DDGS is None:
            raise RuntimeError("Neither 'ddgs' nor 'duckduckgo-search' is installed.")
        kwargs: dict[str, Any] = {"timeout": int(SETTINGS.search_timeout_sec)}
        if SETTINGS.upstream_proxy:
            kwargs["proxy"] = SETTINGS.upstream_proxy
        return DDGS(**kwargs)

    @staticmethod
    def _compose_query(query: str, site: str | None = None, filetype: str | None = None) -> str:
        parts = [query.strip()]
        if site:
            clean_site = site.strip().removeprefix("https://").removeprefix("http://").strip("/")
            if clean_site:
                parts.append(f"site:{clean_site}")
        if filetype:
            clean_ft = filetype.strip().lstrip(".")
            if clean_ft:
                parts.append(f"filetype:{clean_ft}")
        return " ".join(parts)

    async def _run_ddgs(self, fn: Any, *args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        async with self._semaphore:
            return await asyncio.wait_for(
                asyncio.to_thread(fn, *args, **kwargs),
                timeout=SETTINGS.search_timeout_sec + 2.0,
            )

    def _call_method_safely(self, method_name: str, query: str, **kwargs: Any) -> list[dict[str, Any]]:
        """Invoke a DDGS method, gracefully stripping optional kwargs unsupported by older versions."""
        client = self._build_ddgs()
        method = getattr(client, method_name, None)
        if method is None:
            raise RuntimeError(f"DDGS backend does not support '{method_name}' in package '{DDGS_PACKAGE}'.")

        filtered = {k: v for k, v in kwargs.items() if v is not None}
        try:
            raw = method(query, **filtered)
        except TypeError:
            # Fallback for older duckduckgo_search signatures that omit 'backend'
            filtered.pop("backend", None)
            raw = method(query, **filtered)
        return list(raw or [])

    async def search_text(self, req: TextSearchRequest) -> TextSearchResponse:
        effective_query = self._compose_query(req.query, req.site, req.filetype)
        primary_region = (req.region or SETTINGS.default_region).strip()
        fallback_region = SETTINGS.fallback_region
        limit = min(req.max_results, SETTINGS.max_results_cap)

        cache_key = self.cache.make_key(
            "text",
            {
                "q": effective_query,
                "max": limit,
                "region": primary_region,
                "safe": req.safesearch,
                "time": req.timelimit,
                "backend": req.backend,
            },
        )
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return TextSearchResponse(**{**cached, "cached": True})

        region_used = primary_region
        try:
            raw = await self._run_ddgs(
                self._call_method_safely,
                "text",
                effective_query,
                region=primary_region,
                safesearch=req.safesearch,
                timelimit=req.timelimit,
                max_results=limit,
                backend=req.backend,
            )
            if not raw and primary_region != fallback_region:
                region_used = fallback_region
                raw = await self._run_ddgs(
                    self._call_method_safely,
                    "text",
                    effective_query,
                    region=fallback_region,
                    safesearch=req.safesearch,
                    timelimit=req.timelimit,
                    max_results=limit,
                    backend=req.backend,
                )

            items = [
                TextResultItem(
                    title=str(r.get("title") or "").strip(),
                    snippet=str(r.get("body") or r.get("snippet") or "").strip(),
                    url=str(r.get("href") or r.get("url") or "").strip(),
                )
                for r in raw
                if r.get("href") or r.get("url")
            ][:limit]

            payload = {
                "ok": True,
                "query": effective_query,
                "region_used": region_used,
                "cached": False,
                "count": len(items),
                "results": [dump_model(item) for item in items],
                "error": None,
            }
            if req.use_cache and items:
                self.cache.set(cache_key, payload)
            return TextSearchResponse(**payload)

        except Exception as exc:
            logger.warning("Text search failed for '%s': %s", effective_query, exc)
            return TextSearchResponse(
                ok=False,
                query=effective_query,
                region_used=region_used,
                count=0,
                results=[],
                error=str(exc),
            )

    async def search_news(self, req: NewsSearchRequest) -> NewsSearchResponse:
        primary_region = (req.region or SETTINGS.default_region).strip()
        fallback_region = SETTINGS.fallback_region
        limit = min(req.max_results, SETTINGS.max_results_cap)

        cache_key = self.cache.make_key(
            "news",
            {
                "q": req.query,
                "max": limit,
                "region": primary_region,
                "safe": req.safesearch,
                "time": req.timelimit,
                "backend": req.backend,
            },
        )
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return NewsSearchResponse(**{**cached, "cached": True})

        region_used = primary_region
        try:
            raw = await self._run_ddgs(
                self._call_method_safely,
                "news",
                req.query,
                region=primary_region,
                safesearch=req.safesearch,
                timelimit=req.timelimit,
                max_results=limit,
                backend=req.backend,
            )
            if not raw and primary_region != fallback_region:
                region_used = fallback_region
                raw = await self._run_ddgs(
                    self._call_method_safely,
                    "news",
                    req.query,
                    region=fallback_region,
                    safesearch=req.safesearch,
                    timelimit=req.timelimit,
                    max_results=limit,
                    backend=req.backend,
                )

            items = [
                NewsResultItem(
                    title=str(r.get("title") or "").strip(),
                    snippet=str(r.get("body") or "").strip(),
                    url=str(r.get("url") or r.get("href") or "").strip(),
                    source=str(r.get("source") or "").strip(),
                    date=str(r.get("date") or "").strip(),
                    image=str(r.get("image") or "").strip(),
                )
                for r in raw
                if r.get("url") or r.get("href")
            ][:limit]

            payload = {
                "ok": True,
                "query": req.query,
                "region_used": region_used,
                "cached": False,
                "count": len(items),
                "results": [dump_model(item) for item in items],
                "error": None,
            }
            if req.use_cache and items:
                self.cache.set(cache_key, payload, ttl_sec=min(SETTINGS.cache_ttl_sec, 180))
            return NewsSearchResponse(**payload)

        except Exception as exc:
            logger.warning("News search failed for '%s': %s", req.query, exc)
            return NewsSearchResponse(
                ok=False,
                query=req.query,
                region_used=region_used,
                count=0,
                results=[],
                error=str(exc),
            )

    async def search_images(self, req: ImageSearchRequest) -> ImageSearchResponse:
        primary_region = (req.region or SETTINGS.default_region).strip()
        fallback_region = SETTINGS.fallback_region
        limit = min(req.max_results, SETTINGS.max_results_cap)

        cache_key = self.cache.make_key("images", dump_model(req, exclude={"use_cache"}))
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return ImageSearchResponse(**{**cached, "cached": True})

        region_used = primary_region
        try:
            kwargs = {
                "region": primary_region,
                "safesearch": req.safesearch,
                "size": req.size,
                "color": req.color,
                "type_image": req.type_image,
                "layout": req.layout,
                "license_image": req.license_image,
                "max_results": limit,
            }
            raw = await self._run_ddgs(self._call_method_safely, "images", req.query, **kwargs)
            if not raw and primary_region != fallback_region:
                region_used = fallback_region
                kwargs["region"] = fallback_region
                raw = await self._run_ddgs(self._call_method_safely, "images", req.query, **kwargs)

            items = [
                ImageResultItem(
                    title=str(r.get("title") or "").strip(),
                    image_url=str(r.get("image") or "").strip(),
                    thumbnail_url=str(r.get("thumbnail") or "").strip(),
                    source_url=str(r.get("url") or "").strip(),
                    source=str(r.get("source") or "").strip(),
                    width=r.get("width") if isinstance(r.get("width"), int) else None,
                    height=r.get("height") if isinstance(r.get("height"), int) else None,
                )
                for r in raw
                if r.get("image")
            ][:limit]

            payload = {
                "ok": True,
                "query": req.query,
                "region_used": region_used,
                "cached": False,
                "count": len(items),
                "results": [dump_model(item) for item in items],
                "error": None,
            }
            if req.use_cache and items:
                self.cache.set(cache_key, payload)
            return ImageSearchResponse(**payload)

        except Exception as exc:
            logger.warning("Image search failed for '%s': %s", req.query, exc)
            return ImageSearchResponse(
                ok=False,
                query=req.query,
                region_used=region_used,
                count=0,
                results=[],
                error=str(exc),
            )

    async def search_videos(self, req: VideoSearchRequest) -> VideoSearchResponse:
        primary_region = (req.region or SETTINGS.default_region).strip()
        fallback_region = SETTINGS.fallback_region
        limit = min(req.max_results, SETTINGS.max_results_cap)

        cache_key = self.cache.make_key("videos", dump_model(req, exclude={"use_cache"}))
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return VideoSearchResponse(**{**cached, "cached": True})

        region_used = primary_region
        try:
            kwargs = {
                "region": primary_region,
                "safesearch": req.safesearch,
                "timelimit": req.timelimit,
                "resolution": req.resolution,
                "duration": req.duration,
                "max_results": limit,
            }
            raw = await self._run_ddgs(self._call_method_safely, "videos", req.query, **kwargs)
            if not raw and primary_region != fallback_region:
                region_used = fallback_region
                kwargs["region"] = fallback_region
                raw = await self._run_ddgs(self._call_method_safely, "videos", req.query, **kwargs)

            items: list[VideoResultItem] = []
            for r in raw[:limit]:
                images = r.get("images") or {}
                thumb = ""
                if isinstance(images, dict):
                    thumb = str(images.get("large") or images.get("medium") or images.get("small") or "")
                url = str(r.get("content") or r.get("embed_url") or "").strip()
                if not url:
                    continue
                items.append(
                    VideoResultItem(
                        title=str(r.get("title") or "").strip(),
                        url=url,
                        description=str(r.get("description") or "").strip(),
                        duration=str(r.get("duration") or "").strip(),
                        publisher=str(r.get("publisher") or "").strip(),
                        published=str(r.get("published") or "").strip(),
                        thumbnail=thumb,
                    )
                )

            payload = {
                "ok": True,
                "query": req.query,
                "region_used": region_used,
                "cached": False,
                "count": len(items),
                "results": [dump_model(item) for item in items],
                "error": None,
            }
            if req.use_cache and items:
                self.cache.set(cache_key, payload)
            return VideoSearchResponse(**payload)

        except Exception as exc:
            logger.warning("Video search failed for '%s': %s", req.query, exc)
            return VideoSearchResponse(
                ok=False,
                query=req.query,
                region_used=region_used,
                count=0,
                results=[],
                error=str(exc),
            )

    async def search_books(self, req: BookSearchRequest) -> BookSearchResponse:
        limit = min(req.max_results, SETTINGS.max_results_cap)
        cache_key = self.cache.make_key("books", {"q": req.query, "max": limit})
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return BookSearchResponse(**{**cached, "cached": True})

        try:
            raw = await self._run_ddgs(self._call_method_safely, "books", req.query, max_results=limit)
            items = [
                BookResultItem(
                    title=str(r.get("title") or "").strip(),
                    author=str(r.get("author") or "").strip(),
                    publisher=str(r.get("publisher") or "").strip(),
                    info=str(r.get("info") or "").strip(),
                    url=str(r.get("url") or "").strip(),
                    thumbnail=str(r.get("thumbnail") or "").strip(),
                )
                for r in raw[:limit]
            ]
            payload = {
                "ok": True,
                "query": req.query,
                "cached": False,
                "count": len(items),
                "results": [dump_model(item) for item in items],
                "error": None,
            }
            if req.use_cache and items:
                self.cache.set(cache_key, payload)
            return BookSearchResponse(**payload)
        except Exception as exc:
            logger.warning("Book search failed for '%s': %s", req.query, exc)
            return BookSearchResponse(ok=False, query=req.query, count=0, results=[], error=str(exc))

    async def _fetch_wiki_lang(self, client: httpx.AsyncClient, query: str, lang: str) -> dict[str, Any] | None:
        search_url = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "opensearch",
            "search": query,
            "limit": 1,
            "namespace": 0,
            "format": "json",
        }
        resp = await client.get(search_url, params=params)
        if resp.status_code != 200:
            return None
        data = resp.json()
        if not isinstance(data, list) or len(data) < 2 or not data[1]:
            return None

        best_title = str(data[1][0])
        summary_url = f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote(best_title.replace(' ', '_'))}"
        s_resp = await client.get(summary_url)
        if s_resp.status_code != 200:
            return None
        summary = s_resp.json()
        return {
            "lang_used": lang,
            "title": str(summary.get("title") or best_title),
            "description": str(summary.get("description") or ""),
            "summary": str(summary.get("extract") or ""),
            "url": str((summary.get("content_urls") or {}).get("desktop", {}).get("page") or ""),
            "thumbnail": str((summary.get("thumbnail") or {}).get("source") or ""),
        }

    async def search_wiki(self, req: WikiSearchRequest) -> WikiSearchResponse:
        cache_key = self.cache.make_key(
            "wiki",
            {"q": req.query, "lang": req.lang, "fb": req.fallback_lang},
        )
        if req.use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                return WikiSearchResponse(**{**cached, "cached": True})

        client_kwargs: dict[str, Any] = {
            "headers": WIKI_HEADERS,
            "timeout": SETTINGS.search_timeout_sec,
            "follow_redirects": True,
        }
        if SETTINGS.upstream_proxy:
            client_kwargs["proxy"] = SETTINGS.upstream_proxy

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                found = await self._fetch_wiki_lang(client, req.query, req.lang)
                if found is None and req.fallback_lang and req.fallback_lang != req.lang:
                    found = await self._fetch_wiki_lang(client, req.query, req.fallback_lang)

            if found is None:
                return WikiSearchResponse(ok=False, query=req.query, error="No Wikipedia article found.")

            payload = {"ok": True, "query": req.query, "cached": False, **found, "error": None}
            if req.use_cache:
                self.cache.set(cache_key, payload, ttl_sec=max(SETTINGS.cache_ttl_sec, 600))
            return WikiSearchResponse(**payload)
        except Exception as exc:
            logger.warning("Wikipedia lookup failed for '%s': %s", req.query, exc)
            return WikiSearchResponse(ok=False, query=req.query, error=str(exc))

    async def search_multi(self, req: MultiSearchRequest) -> MultiSearchResponse:
        tasks: dict[str, Any] = {}
        for kind in req.include:
            if kind == "text":
                tasks["text"] = self.search_text(
                    TextSearchRequest(
                        query=req.query,
                        max_results=req.max_results,
                        region=req.region,
                        timelimit=req.timelimit,
                        use_cache=req.use_cache,
                    )
                )
            elif kind == "news":
                tasks["news"] = self.search_news(
                    NewsSearchRequest(
                        query=req.query,
                        max_results=req.max_results,
                        region=req.region,
                        timelimit=req.timelimit or "w",
                        use_cache=req.use_cache,
                    )
                )
            elif kind == "images":
                tasks["images"] = self.search_images(
                    ImageSearchRequest(
                        query=req.query,
                        max_results=req.max_results,
                        region=req.region,
                        use_cache=req.use_cache,
                    )
                )
            elif kind == "videos":
                tasks["videos"] = self.search_videos(
                    VideoSearchRequest(
                        query=req.query,
                        max_results=req.max_results,
                        region=req.region,
                        timelimit=req.timelimit,
                        use_cache=req.use_cache,
                    )
                )
            elif kind == "wiki":
                lang = "vi" if (req.region or SETTINGS.default_region).startswith("vn") else "en"
                tasks["wiki"] = self.search_wiki(
                    WikiSearchRequest(query=req.query, lang=lang, use_cache=req.use_cache)
                )

        keys = list(tasks.keys())
        outcomes = await asyncio.gather(*tasks.values(), return_exceptions=True)

        merged: dict[str, Any] = {}
        any_ok = False
        for key, outcome in zip(keys, outcomes):
            if isinstance(outcome, Exception):
                merged[key] = {"ok": False, "error": str(outcome)}
            else:
                dumped = dump_model(outcome)
                merged[key] = dumped
                if dumped.get("ok"):
                    any_ok = True

        return MultiSearchResponse(ok=any_ok, query=req.query, results=merged)

    async def search_deep(self, req: DeepSearchRequest) -> DeepSearchResponse:
        text_resp = await self.search_text(
            TextSearchRequest(
                query=req.query,
                max_results=req.max_results,
                region=req.region,
                timelimit=req.timelimit,
                use_cache=req.use_cache,
            )
        )
        if not text_resp.ok or not text_resp.results:
            return DeepSearchResponse(
                ok=False,
                query=req.query,
                region_used=text_resp.region_used,
                count=0,
                results=[],
                error=text_resp.error or "No search results to scrape.",
            )

        targets = text_resp.results[: req.scrape_top]
        extracts = await asyncio.gather(
            *[
                extract_url_content(
                    item.url,
                    cache=self.cache,
                    max_chars=req.max_chars_per_page,
                    include_links=False,
                    use_cache=req.use_cache,
                )
                for item in targets
            ],
            return_exceptions=True,
        )

        deep_items: list[DeepSearchItem] = []
        for idx, item in enumerate(text_resp.results):
            extracted_text = ""
            extract_ok = False
            if idx < len(extracts) and not isinstance(extracts[idx], Exception):
                ext = extracts[idx]
                if ext.ok:
                    extracted_text = ext.content
                    extract_ok = True
            deep_items.append(
                DeepSearchItem(
                    title=item.title,
                    url=item.url,
                    snippet=item.snippet,
                    extracted_text=extracted_text,
                    extract_ok=extract_ok,
                )
            )

        return DeepSearchResponse(
            ok=True,
            query=req.query,
            region_used=text_resp.region_used,
            count=len(deep_items),
            results=deep_items,
            error=None,
        )
