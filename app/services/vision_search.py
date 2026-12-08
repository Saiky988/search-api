"""Free multi-engine Reverse Image Search with strict timeout and fail-safe fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from app.config import SETTINGS
from app.schemas import VisionMatchItem, VisionSearchRequest, VisionSearchResponse
from app.security import validate_public_url

logger = logging.getLogger("vps_search.vision")

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

BING_KNOWLEDGE_URL = "https://www.bing.com/images/api/custom/knowledge"
BING_SBI_URL = "https://www.bing.com/images/search?view=detailv2&iss=sbiupload&FORM=SBIHMP"
GOOGLE_LENS_UPLOAD_URL = "https://lens.google.com/v3/upload"
YANDEX_UPLOAD_URL = "https://yandex.com/images-apphost/image-download"
TRACE_MOE_URL = "https://api.trace.moe/search?anilistInfo"

RE_DATA_URI = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)
RE_LENS_QUOTED_TITLES = re.compile(r'"(https?://[^"]+)"[^"\[\]]{0,120}"([^"\\]{4,140})"')


def _extract_domain(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")
    except Exception:
        return ""


def _decode_base64_image(raw: str, default_mime: str) -> tuple[bytes, str]:
    cleaned = raw.strip()
    mime = default_mime or "image/jpeg"
    match = RE_DATA_URI.match(cleaned)
    if match:
        mime = match.group("mime").strip() or mime
        cleaned = match.group("data").strip()

    try:
        data = base64.b64decode(cleaned, validate=False)
    except Exception as exc:
        raise ValueError(f"Invalid base64 image payload: {exc}") from exc

    if not data:
        raise ValueError("Decoded image payload is empty.")
    if len(data) > SETTINGS.max_image_bytes:
        raise ValueError(f"Image exceeds max size of {SETTINGS.max_image_bytes} bytes.")
    return data, mime


async def _download_image_from_url(client: httpx.AsyncClient, url: str) -> tuple[bytes, str]:
    safe_url = validate_public_url(url)
    async with client.stream("GET", safe_url, headers=BROWSER_HEADERS) as resp:
        resp.raise_for_status()
        validate_public_url(str(resp.url))
        mime = (resp.headers.get("content-type") or "image/jpeg").split(";")[0].strip()
        chunks: list[bytes] = []
        total = 0
        async for chunk in resp.aiter_bytes():
            total += len(chunk)
            if total > SETTINGS.max_image_bytes:
                raise ValueError(f"Remote image exceeds max size of {SETTINGS.max_image_bytes} bytes.")
            chunks.append(chunk)
        data = b"".join(chunks)
        if not data:
            raise ValueError("Downloaded image is empty.")
        return data, mime


def _dedupe_matches(items: list[VisionMatchItem], limit: int) -> list[VisionMatchItem]:
    seen: set[str] = set()
    out: list[VisionMatchItem] = []
    for item in items:
        key = (item.url or item.title).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
        if len(out) >= limit:
            break
    return out


def _parse_bing_knowledge_json(data: dict[str, Any], max_matches: int) -> tuple[list[str], list[VisionMatchItem], list[str]]:
    best_guess: list[str] = []
    matches: list[VisionMatchItem] = []
    similar_images: list[str] = []

    tags = data.get("tags") or []
    for tag in tags:
        display = str(tag.get("displayName") or "").strip()
        if display and display not in best_guess:
            best_guess.append(display)

        for action in tag.get("actions") or []:
            action_type = str(action.get("actionType") or "")
            if action_type == "BestRepresentativeQuery":
                name = str(action.get("displayName") or "").strip()
                if name and name not in best_guess:
                    best_guess.insert(0, name)

            action_data = action.get("data") or {}
            values = action_data.get("value") or []
            if action_type in {"PagesIncluding", "VisualSearch", "ProductVisualSearch"}:
                for val in values:
                    title = str(val.get("name") or "").strip()
                    page_url = str(val.get("hostPageUrl") or val.get("webSearchUrl") or "").strip()
                    thumb = str(val.get("thumbnailUrl") or val.get("contentUrl") or "").strip()
                    if title or page_url:
                        matches.append(
                            VisionMatchItem(
                                title=title or _extract_domain(page_url),
                                url=page_url,
                                domain=_extract_domain(page_url),
                                thumbnail=thumb,
                            )
                        )
                    if thumb and len(similar_images) < 8 and thumb not in similar_images:
                        similar_images.append(thumb)

            elif action_type == "RelatedSearches":
                for val in values:
                    text = str(val.get("text") or val.get("displayText") or "").strip()
                    if text and text not in best_guess:
                        best_guess.append(text)

    return best_guess[:8], _dedupe_matches(matches, max_matches), similar_images


async def _search_bing_visual(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    mime_type: str,
    max_matches: int,
) -> VisionSearchResponse | None:
    """Engine 1: Bing Visual Search knowledge endpoint with HTML sbiupload fallback."""
    knowledge_req = {
        "knowledgeRequest": {
            "invokedSkills": [
                "BestRepresentativeQuery",
                "PagesIncluding",
                "SimilarImages",
                "RelatedSearches",
                "EntityLinking",
            ],
            "invokedSkillsRequestData": {"enableEntityData": True},
        }
    }
    ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
    files = {
        "knowledgeRequest": (None, json.dumps(knowledge_req), "application/json"),
        "image": (f"query.{ext}", image_bytes, mime_type),
    }

    # Attempt 1A: Bing custom knowledge JSON endpoint
    try:
        resp = await client.post(
            BING_KNOWLEDGE_URL,
            params={"mkt": "vi-VN", "setlang": "vi"},
            headers={**BROWSER_HEADERS, "Referer": "https://www.bing.com/visualsearch"},
            files=files,
        )
        if resp.status_code == 200 and "application/json" in (resp.headers.get("content-type") or ""):
            parsed = resp.json()
            best_guess, matches, similar = _parse_bing_knowledge_json(parsed, max_matches)
            if best_guess or matches:
                return VisionSearchResponse(
                    ok=True,
                    engine="bing_visual_knowledge",
                    best_guess=best_guess,
                    matches=matches,
                    similar_images=similar,
                )
    except Exception as exc:
        logger.debug("Bing knowledge endpoint error: %s", exc)

    # Attempt 1B: Bing sbiupload HTML endpoint
    try:
        b64_payload = base64.b64encode(image_bytes).decode("ascii")
        resp = await client.post(
            BING_SBI_URL,
            headers={
                **BROWSER_HEADERS,
                "Origin": "https://www.bing.com",
                "Referer": "https://www.bing.com/images",
            },
            data={"imageBin": b64_payload},
        )
        if resp.status_code == 200 and resp.text:
            soup = BeautifulSoup(resp.text, "html.parser")
            best_guess: list[str] = []
            matches: list[VisionMatchItem] = []

            for sel in (".bestGuess", ".ent_cnt .tit", ".richEntityTitle", "h2.b_entityTitle"):
                for el in soup.select(sel):
                    txt = el.get_text(" ", strip=True)
                    if txt and txt not in best_guess:
                        best_guess.append(txt)

            for a in soup.select("a.tit, a.ptitle, .pagesIncluding a[href^='http']"):
                title = a.get_text(" ", strip=True)
                href = str(a.get("href") or "").strip()
                if title and href.startswith(("http://", "https://")):
                    matches.append(
                        VisionMatchItem(title=title, url=href, domain=_extract_domain(href))
                    )

            deduped = _dedupe_matches(matches, max_matches)
            if best_guess or deduped:
                return VisionSearchResponse(
                    ok=True,
                    engine="bing_sbi_html",
                    best_guess=best_guess[:8],
                    matches=deduped,
                )
    except Exception as exc:
        logger.debug("Bing sbiupload fallback error: %s", exc)

    return None


async def _search_google_lens(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    mime_type: str,
    max_matches: int,
) -> VisionSearchResponse | None:
    """Engine 2: Google Lens v3 upload endpoint (best-effort HTML extraction)."""
    ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
    try:
        resp = await client.post(
            GOOGLE_LENS_UPLOAD_URL,
            params={"hl": "vi", "re": "df", "st": "1"},
            headers={
                **BROWSER_HEADERS,
                "Origin": "https://lens.google.com",
                "Referer": "https://lens.google.com/",
            },
            files={"encoded_image": (f"image.{ext}", image_bytes, mime_type)},
            cookies={"SOCS": "CAESHAgBEhJnd3NfMjAyNDA5MDUtMF9SQzIaAnZpIAEaBgiA_MC2Bg"},
        )
        if resp.status_code != 200 or not resp.text:
            return None

        matches: list[VisionMatchItem] = []
        best_guess: list[str] = []

        # Extract candidate title/URL pairs embedded in Lens initial data blocks
        for url, title in RE_LENS_QUOTED_TITLES.findall(resp.text):
            if any(skip in url for skip in ("gstatic.com", "google.com/search", "googleapis.com", "googleusercontent.com")):
                continue
            clean_title = title.strip()
            if len(clean_title) < 4:
                continue
            matches.append(
                VisionMatchItem(title=clean_title, url=url, domain=_extract_domain(url))
            )
            if len(matches) >= max_matches * 2:
                break

        deduped = _dedupe_matches(matches, max_matches)
        if deduped:
            best_guess = [m.title for m in deduped[:3]]
            return VisionSearchResponse(
                ok=True,
                engine="google_lens",
                best_guess=best_guess,
                matches=deduped,
            )
    except Exception as exc:
        logger.debug("Google Lens fallback error: %s", exc)
    return None


async def _search_yandex_cbir(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    mime_type: str,
    max_matches: int,
) -> VisionSearchResponse | None:
    """Engine 3: Yandex CBIR upload + imageview HTML parser."""
    try:
        upload = await client.post(
            YANDEX_UPLOAD_URL,
            params={"cbird": "111", "images_avatars_size": "preview", "images_avatars_namespace": "images-cbir"},
            headers={**BROWSER_HEADERS, "Content-Type": mime_type},
            content=image_bytes,
        )
        if upload.status_code != 200:
            return None
        info = upload.json()
        img_url = info.get("url")
        if not img_url:
            return None

        page = await client.get(
            "https://yandex.com/images/search",
            params={"rpt": "imageview", "url": img_url},
            headers=BROWSER_HEADERS,
        )
        if page.status_code != 200 or not page.text:
            return None

        soup = BeautifulSoup(page.text, "html.parser")
        best_guess: list[str] = []
        matches: list[VisionMatchItem] = []

        for tag in soup.select(".CbirTags-Item, .Tags-Item, .Button2-Text"):
            txt = tag.get_text(" ", strip=True)
            if 2 <= len(txt) <= 80 and txt not in best_guess:
                best_guess.append(txt)
                if len(best_guess) >= 6:
                    break

        for card in soup.select(".CbirSites-Item, .other-sites__item"):
            link = card.select_one("a[href^='http']")
            if not link:
                continue
            href = str(link.get("href") or "").strip()
            title = link.get_text(" ", strip=True)
            if title and href:
                matches.append(VisionMatchItem(title=title, url=href, domain=_extract_domain(href)))

        deduped = _dedupe_matches(matches, max_matches)
        if best_guess or deduped:
            return VisionSearchResponse(
                ok=True,
                engine="yandex_cbir",
                best_guess=best_guess,
                matches=deduped,
            )
    except Exception as exc:
        logger.debug("Yandex CBIR fallback error: %s", exc)
    return None


async def _search_trace_moe(
    client: httpx.AsyncClient,
    image_bytes: bytes,
    mime_type: str,
    max_matches: int,
) -> VisionSearchResponse | None:
    """Specialized free engine for anime screenshots via Trace.moe public API."""
    try:
        resp = await client.post(
            TRACE_MOE_URL,
            headers={"Content-Type": mime_type, "User-Agent": BROWSER_HEADERS["User-Agent"]},
            content=image_bytes,
        )
        if resp.status_code != 200:
            return None
        data = resp.json()
        results = data.get("result") or []
        if not results:
            return None

        best_guess: list[str] = []
        matches: list[VisionMatchItem] = []
        for entry in results[:max_matches]:
            anilist = entry.get("anilist") or {}
            titles = anilist.get("title") or {} if isinstance(anilist, dict) else {}
            title = str(
                titles.get("english")
                or titles.get("romaji")
                or titles.get("native")
                or entry.get("filename")
                or "Unknown Anime"
            ).strip()
            sim = round(float(entry.get("similarity") or 0.0) * 100.0, 1)
            ep = entry.get("episode")
            label = f"{title} (Ep {ep}, {sim}%)" if ep is not None else f"{title} ({sim}%)"
            if title not in best_guess:
                best_guess.append(title)
            anilist_id = anilist.get("id") if isinstance(anilist, dict) else None
            url = f"https://anilist.co/anime/{anilist_id}" if anilist_id else ""
            matches.append(
                VisionMatchItem(
                    title=label,
                    url=url,
                    domain="anilist.co" if url else "",
                    thumbnail=str(entry.get("image") or ""),
                    snippet=f"Timestamp: {int(entry.get('from') or 0)}s - {int(entry.get('to') or 0)}s",
                )
            )

        return VisionSearchResponse(
            ok=True,
            engine="trace_moe",
            best_guess=best_guess[:5],
            matches=matches,
            extra={"top_similarity_pct": round(float(results[0].get("similarity") or 0.0) * 100.0, 2)},
        )
    except Exception as exc:
        logger.debug("Trace.moe search error: %s", exc)
    return None


async def _run_pipeline(req: VisionSearchRequest) -> VisionSearchResponse:
    client_kwargs: dict[str, Any] = {
        "timeout": SETTINGS.vision_timeout_sec,
        "follow_redirects": True,
    }
    if SETTINGS.upstream_proxy:
        client_kwargs["proxy"] = SETTINGS.upstream_proxy

    async with httpx.AsyncClient(**client_kwargs) as client:
        if req.image_base64:
            image_bytes, mime_type = _decode_base64_image(req.image_base64, req.mime_type)
        elif req.image_url:
            image_bytes, mime_type = await _download_image_from_url(client, req.image_url)
        else:
            return VisionSearchResponse(ok=False, matches=[], error="Missing image input.")

        engines = (
            [_search_trace_moe, _search_bing_visual, _search_google_lens]
            if req.mode == "anime"
            else [_search_bing_visual, _search_google_lens, _search_yandex_cbir]
        )

        for engine_fn in engines:
            result = await engine_fn(client, image_bytes, mime_type, req.max_matches)
            if result is not None and result.ok and (result.best_guess or result.matches):
                return result

    return VisionSearchResponse(
        ok=False,
        engine=None,
        best_guess=[],
        matches=[],
        error="No visual matches found or upstream engines rate-limited; fallback to vision LLM.",
    )


async def perform_vision_search(req: VisionSearchRequest) -> VisionSearchResponse:
    """Guaranteed non-crashing Reverse Image Search with hard 10s (configurable) timeout."""
    try:
        return await asyncio.wait_for(_run_pipeline(req), timeout=SETTINGS.vision_timeout_sec)
    except asyncio.TimeoutError:
        logger.warning("Vision search timed out after %.1fs", SETTINGS.vision_timeout_sec)
        return VisionSearchResponse(
            ok=False,
            engine=None,
            best_guess=[],
            matches=[],
            error=f"Reverse image search timed out after {SETTINGS.vision_timeout_sec}s.",
        )
    except Exception as exc:
        logger.warning("Vision search failed safely: %s", exc)
        return VisionSearchResponse(
            ok=False,
            engine=None,
            best_guess=[],
            matches=[],
            error=str(exc),
        )
