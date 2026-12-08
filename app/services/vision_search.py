"""Free multi-engine Reverse Image Search with strict timeout and fail-safe fallback."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
from typing import Any
from urllib.parse import quote, urlparse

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
BING_SBI_BY_URL = "https://www.bing.com/images/search"
GOOGLE_LENS_UPLOAD_URL = "https://lens.google.com/v3/upload"
GOOGLE_LENS_BY_URL = "https://lens.google.com/uploadbyurl"
YANDEX_UPLOAD_URL = "https://yandex.com/images-apphost/image-download"
TRACE_MOE_URL = "https://api.trace.moe/search?anilistInfo"

RE_DATA_URI = re.compile(r"^data:(?P<mime>[^;]+);base64,(?P<data>.+)$", re.DOTALL)
RE_LENS_QUOTED_TITLES = re.compile(r'"(https?://[^"]+)"[^"\[\]]{0,120}"([^"\\]{4,140})"')
RE_BING_EMBEDDED_MATCH = re.compile(
    r'"name"\s*:\s*"([^"\\]{3,160})"[^\}]{0,400}"hostPageUrl"\s*:\s*"(https?://[^"]+)"'
)
RE_BING_BEST_GUESS = re.compile(
    r'"actionType"\s*:\s*"BestRepresentativeQuery"[^\}]{0,250}"displayName"\s*:\s*"([^"\\]{2,120})"'
)


def _extract_domain(url: str) -> str:
    try:
        return (urlparse(url).hostname or "").lower().removeprefix("www.")
    except Exception:
        return ""


def _unescape_json_str(raw: str) -> str:
    try:
        return json.loads(f'"{raw}"')
    except Exception:
        return raw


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


def _parse_bing_knowledge_json(
    data: dict[str, Any], max_matches: int
) -> tuple[list[str], list[VisionMatchItem], list[str]]:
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


def _parse_bing_html(html: str, max_matches: int) -> tuple[list[str], list[VisionMatchItem]]:
    best_guess: list[str] = []
    matches: list[VisionMatchItem] = []

    # 1. Embedded JSON blocks inside Bing HTML response
    for guess in RE_BING_BEST_GUESS.findall(html):
        clean = _unescape_json_str(guess).strip()
        if clean and clean not in best_guess:
            best_guess.append(clean)

    for raw_title, raw_url in RE_BING_EMBEDDED_MATCH.findall(html):
        title = _unescape_json_str(raw_title).strip()
        url = _unescape_json_str(raw_url).strip()
        if title and url.startswith(("http://", "https://")):
            matches.append(VisionMatchItem(title=title, url=url, domain=_extract_domain(url)))
            if len(matches) >= max_matches * 2:
                break

    # 2. Classic DOM selectors fallback
    if not best_guess or not matches:
        soup = BeautifulSoup(html, "html.parser")
        for sel in (".bestGuess", ".ent_cnt .tit", ".richEntityTitle", "h2.b_entityTitle"):
            for el in soup.select(sel):
                txt = el.get_text(" ", strip=True)
                if txt and txt not in best_guess:
                    best_guess.append(txt)

        for a in soup.select("a.tit, a.ptitle, .pagesIncluding a[href^='http']"):
            title = a.get_text(" ", strip=True)
            href = str(a.get("href") or "").strip()
            if title and href.startswith(("http://", "https://")):
                matches.append(VisionMatchItem(title=title, url=href, domain=_extract_domain(href)))

    return best_guess[:8], _dedupe_matches(matches, max_matches)


async def _search_bing_visual(
    client: httpx.AsyncClient,
    image_bytes: bytes | None,
    mime_type: str,
    image_url: str | None,
    max_matches: int,
    attempts: list[str],
) -> VisionSearchResponse | None:
    """Engine 1: Bing Visual Search knowledge JSON endpoint + HTML sbiupload fallback."""
    invoked_skills = [
        "BestRepresentativeQuery",
        "PagesIncluding",
        "SimilarImages",
        "RelatedSearches",
        "EntityLinking",
    ]

    # Attempt 1A: Bing custom knowledge JSON endpoint (URL mode or binary upload mode)
    try:
        if image_url:
            knowledge_req: dict[str, Any] = {
                "imageInfo": {"url": image_url},
                "knowledgeRequest": {
                    "invokedSkills": invoked_skills,
                    "invokedSkillsRequestData": {"enableEntityData": True},
                },
            }
            files: dict[str, Any] = {
                "knowledgeRequest": (None, json.dumps(knowledge_req), "application/json"),
            }
        elif image_bytes:
            knowledge_req = {
                "knowledgeRequest": {
                    "invokedSkills": invoked_skills,
                    "invokedSkillsRequestData": {"enableEntityData": True},
                }
            }
            ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
            files = {
                "knowledgeRequest": (None, json.dumps(knowledge_req), "application/json"),
                "image": (f"query.{ext}", image_bytes, mime_type),
            }
        else:
            files = {}

        if files:
            resp = await client.post(
                BING_KNOWLEDGE_URL,
                params={"mkt": "vi-VN", "setlang": "vi"},
                headers={**BROWSER_HEADERS, "Referer": "https://www.bing.com/visualsearch"},
                files=files,
            )
            attempts.append(f"bing_knowledge:{resp.status_code}")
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
        attempts.append(f"bing_knowledge:err:{type(exc).__name__}")
        logger.debug("Bing knowledge endpoint error: %s", exc)

    # Attempt 1B: Bing HTML visual search (by URL or sbiupload base64)
    try:
        if image_url:
            resp = await client.get(
                BING_SBI_BY_URL,
                params={
                    "view": "detailv2",
                    "iss": "sbi",
                    "form": "SBIIRP",
                    "q": f"imgurl:{image_url}",
                },
                headers={**BROWSER_HEADERS, "Referer": "https://www.bing.com/images"},
            )
        elif image_bytes:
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
        else:
            return None

        attempts.append(f"bing_html:{resp.status_code}")
        if resp.status_code == 200 and resp.text:
            best_guess, deduped = _parse_bing_html(resp.text, max_matches)
            if best_guess or deduped:
                return VisionSearchResponse(
                    ok=True,
                    engine="bing_sbi_html",
                    best_guess=best_guess,
                    matches=deduped,
                )
    except Exception as exc:
        attempts.append(f"bing_html:err:{type(exc).__name__}")
        logger.debug("Bing sbiupload fallback error: %s", exc)

    return None


async def _search_google_lens(
    client: httpx.AsyncClient,
    image_bytes: bytes | None,
    mime_type: str,
    image_url: str | None,
    max_matches: int,
    attempts: list[str],
) -> VisionSearchResponse | None:
    """Engine 2: Google Lens uploadbyurl / v3 upload endpoint."""
    cookies = {"SOCS": "CAESHAgBEhJnd3NfMjAyNDA5MDUtMF9SQzIaAnZpIAEaBgiA_MC2Bg"}
    try:
        if image_url:
            resp = await client.get(
                GOOGLE_LENS_BY_URL,
                params={"url": image_url, "hl": "vi"},
                headers={**BROWSER_HEADERS, "Referer": "https://lens.google.com/"},
                cookies=cookies,
            )
        elif image_bytes:
            ext = "png" if "png" in mime_type else ("webp" if "webp" in mime_type else "jpg")
            resp = await client.post(
                GOOGLE_LENS_UPLOAD_URL,
                params={"hl": "vi", "re": "df", "st": "1"},
                headers={
                    **BROWSER_HEADERS,
                    "Origin": "https://lens.google.com",
                    "Referer": "https://lens.google.com/",
                },
                files={"encoded_image": (f"image.{ext}", image_bytes, mime_type)},
                cookies=cookies,
            )
        else:
            return None

        attempts.append(f"google_lens:{resp.status_code}")
        if resp.status_code != 200 or not resp.text:
            return None

        matches: list[VisionMatchItem] = []
        for url, title in RE_LENS_QUOTED_TITLES.findall(resp.text):
            if any(
                skip in url
                for skip in (
                    "gstatic.com",
                    "google.com/search",
                    "googleapis.com",
                    "googleusercontent.com",
                    "accounts.google.com",
                    "policies.google.com",
                )
            ):
                continue
            clean_title = _unescape_json_str(title).strip()
            if len(clean_title) < 4:
                continue
            matches.append(VisionMatchItem(title=clean_title, url=url, domain=_extract_domain(url)))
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
        attempts.append(f"google_lens:err:{type(exc).__name__}")
        logger.debug("Google Lens fallback error: %s", exc)
    return None


async def _search_yandex_cbir(
    client: httpx.AsyncClient,
    image_bytes: bytes | None,
    mime_type: str,
    image_url: str | None,
    max_matches: int,
    attempts: list[str],
) -> VisionSearchResponse | None:
    """Engine 3: Yandex CBIR URL or upload + imageview HTML parser."""
    try:
        target_img_url = image_url
        if not target_img_url and image_bytes:
            upload = await client.post(
                YANDEX_UPLOAD_URL,
                params={
                    "cbird": "111",
                    "images_avatars_size": "preview",
                    "images_avatars_namespace": "images-cbir",
                },
                headers={**BROWSER_HEADERS, "Content-Type": mime_type},
                content=image_bytes,
            )
            attempts.append(f"yandex_upload:{upload.status_code}")
            if upload.status_code != 200:
                return None
            target_img_url = upload.json().get("url")

        if not target_img_url:
            return None

        page = await client.get(
            "https://yandex.com/images/search",
            params={"rpt": "imageview", "url": target_img_url},
            headers=BROWSER_HEADERS,
        )
        attempts.append(f"yandex_page:{page.status_code}")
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
        attempts.append(f"yandex:err:{type(exc).__name__}")
        logger.debug("Yandex CBIR fallback error: %s", exc)
    return None


async def _search_trace_moe(
    client: httpx.AsyncClient,
    image_bytes: bytes | None,
    mime_type: str,
    image_url: str | None,
    max_matches: int,
    attempts: list[str],
) -> VisionSearchResponse | None:
    """Specialized free engine for anime screenshots via Trace.moe public API."""
    try:
        if image_url:
            resp = await client.get(
                f"{TRACE_MOE_URL}&url={quote(image_url, safe='')}",
                headers={"User-Agent": BROWSER_HEADERS["User-Agent"]},
            )
        elif image_bytes:
            resp = await client.post(
                TRACE_MOE_URL,
                headers={"Content-Type": mime_type, "User-Agent": BROWSER_HEADERS["User-Agent"]},
                content=image_bytes,
            )
        else:
            return None

        attempts.append(f"trace_moe:{resp.status_code}")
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
        attempts.append(f"trace_moe:err:{type(exc).__name__}")
        logger.debug("Trace.moe search error: %s", exc)
    return None


async def _run_pipeline(req: VisionSearchRequest) -> VisionSearchResponse:
    client_kwargs: dict[str, Any] = {
        "timeout": SETTINGS.vision_timeout_sec,
        "follow_redirects": True,
    }
    if SETTINGS.upstream_proxy:
        client_kwargs["proxy"] = SETTINGS.upstream_proxy

    attempts: list[str] = []

    async with httpx.AsyncClient(**client_kwargs) as client:
        image_bytes: bytes | None = None
        image_url: str | None = None
        mime_type = req.mime_type or "image/jpeg"

        if req.image_base64:
            image_bytes, mime_type = _decode_base64_image(req.image_base64, mime_type)
        elif req.image_url:
            image_url = validate_public_url(req.image_url)
            # Also try downloading bytes lazily if URL-mode engines fail
        else:
            return VisionSearchResponse(ok=False, matches=[], error="Missing image input.")

        engines = (
            [_search_trace_moe, _search_bing_visual, _search_google_lens]
            if req.mode == "anime"
            else [_search_bing_visual, _search_google_lens, _search_yandex_cbir]
        )

        # Pass 1: Use direct image_url if provided (fastest, avoids double bandwidth) or image_bytes
        for engine_fn in engines:
            result = await engine_fn(client, image_bytes, mime_type, image_url, req.max_matches, attempts)
            if result is not None and result.ok and (result.best_guess or result.matches):
                result.extra = {**result.extra, "attempts": attempts}
                return result

        # Pass 2: If URL-mode returned nothing (e.g. hotlink blocked), download bytes and retry Bing upload
        if image_url and image_bytes is None:
            try:
                image_bytes, mime_type = await _download_image_from_url(client, image_url)
                result = await _search_bing_visual(
                    client, image_bytes, mime_type, None, req.max_matches, attempts
                )
                if result is not None and result.ok and (result.best_guess or result.matches):
                    result.extra = {**result.extra, "attempts": attempts}
                    return result
            except Exception as exc:
                attempts.append(f"download_fallback:err:{type(exc).__name__}")

    return VisionSearchResponse(
        ok=False,
        engine=None,
        best_guess=[],
        matches=[],
        extra={"attempts": attempts},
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
