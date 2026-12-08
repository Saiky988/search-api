"""Async webpage content extractor with SSRF guard and size caps."""

from __future__ import annotations

import logging
import re
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup

from app.cache import BoundedTTLCache
from app.config import SETTINGS
from app.schemas import ExtractResponse
from app.security import validate_public_url

logger = logging.getLogger("vps_search.extractor")

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "vi-VN,vi;q=0.9,en-US;q=0.8,en;q=0.7",
}

MAX_HTML_BYTES = 2 * 1024 * 1024  # 2 MB cap per page
NOISE_TAGS = (
    "script",
    "style",
    "noscript",
    "iframe",
    "svg",
    "canvas",
    "form",
    "button",
    "footer",
    "nav",
    "aside",
    "header",
)
RE_MULTI_NEWLINES = re.compile(r"\n{3,}")
RE_MULTI_SPACES = re.compile(r"[ \t]{2,}")


def _clean_text(raw: str) -> str:
    lines = [RE_MULTI_SPACES.sub(" ", line).strip() for line in raw.splitlines()]
    non_empty: list[str] = []
    for line in lines:
        if line:
            non_empty.append(line)
        elif non_empty and non_empty[-1] != "":
            non_empty.append("")
    return RE_MULTI_NEWLINES.sub("\n\n", "\n".join(non_empty)).strip()


def _parse_html(html: str, base_url: str, max_chars: int, include_links: bool) -> dict:
    soup = BeautifulSoup(html, "html.parser")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    desc_tag = soup.find("meta", attrs={"name": "description"}) or soup.find(
        "meta", attrs={"property": "og:description"}
    )
    description = (desc_tag.get("content") or "").strip() if desc_tag else ""

    og_img_tag = soup.find("meta", attrs={"property": "og:image"})
    og_image = (og_img_tag.get("content") or "").strip() if og_img_tag else ""
    if og_image:
        og_image = urljoin(base_url, og_image)

    links: list[str] = []
    if include_links:
        seen: set[str] = set()
        for a in soup.find_all("a", href=True):
            href = urljoin(base_url, str(a["href"]).strip())
            if href.startswith(("http://", "https://")) and href not in seen:
                seen.add(href)
                links.append(href)
                if len(links) >= 50:
                    break

    for tag_name in NOISE_TAGS:
        for node in soup.find_all(tag_name):
            node.decompose()

    main_container = (
        soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
        or soup.body
        or soup
    )

    text = _clean_text(main_container.get_text(separator="\n"))
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars].rstrip() + "..."

    return {
        "title": title,
        "description": description,
        "og_image": og_image,
        "content": text,
        "char_count": len(text),
        "truncated": truncated,
        "links": links,
    }


async def extract_url_content(
    url: str,
    cache: BoundedTTLCache,
    max_chars: int = 8000,
    include_links: bool = False,
    use_cache: bool = True,
) -> ExtractResponse:
    """Fetch a public webpage safely and extract readable text + metadata."""
    capped_chars = min(max(500, max_chars), SETTINGS.max_extract_chars)
    try:
        safe_url = validate_public_url(url)
    except ValueError as exc:
        return ExtractResponse(ok=False, url=url, error=str(exc))

    cache_key = cache.make_key(
        "extract",
        {"url": safe_url, "max_chars": capped_chars, "include_links": include_links},
    )
    if use_cache:
        cached = cache.get(cache_key)
        if cached is not None:
            return ExtractResponse(**{**cached, "cached": True})

    client_kwargs: dict = {
        "headers": BROWSER_HEADERS,
        "timeout": SETTINGS.extract_timeout_sec,
        "follow_redirects": True,
    }
    if SETTINGS.upstream_proxy:
        client_kwargs["proxy"] = SETTINGS.upstream_proxy

    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream("GET", safe_url) as resp:
                resp.raise_for_status()
                final_url = str(resp.url)
                validate_public_url(final_url)

                content_type = (resp.headers.get("content-type") or "").lower()
                if not any(t in content_type for t in ("text/html", "text/plain", "application/xhtml", "application/xml")):
                    return ExtractResponse(
                        ok=False,
                        url=safe_url,
                        final_url=final_url,
                        error=f"Unsupported content-type: {content_type or 'unknown'}",
                    )

                chunks: list[bytes] = []
                total_read = 0
                async for chunk in resp.aiter_bytes():
                    total_read += len(chunk)
                    if total_read > MAX_HTML_BYTES:
                        chunks.append(chunk[: max(0, MAX_HTML_BYTES - (total_read - len(chunk)))])
                        break
                    chunks.append(chunk)

                encoding = resp.encoding or "utf-8"
                body_text = b"".join(chunks).decode(encoding, errors="replace")

        if "text/plain" in content_type:
            cleaned = _clean_text(body_text)
            truncated = len(cleaned) > capped_chars
            if truncated:
                cleaned = cleaned[:capped_chars].rstrip() + "..."
            parsed = {
                "title": "",
                "description": "",
                "og_image": "",
                "content": cleaned,
                "char_count": len(cleaned),
                "truncated": truncated,
                "links": [],
            }
        else:
            parsed = _parse_html(body_text, final_url, capped_chars, include_links)

        result = {
            "ok": True,
            "url": safe_url,
            "final_url": final_url,
            **parsed,
            "cached": False,
            "error": None,
        }
        if use_cache:
            cache.set(cache_key, result)
        return ExtractResponse(**result)

    except Exception as exc:
        logger.warning("Failed to extract %s: %s", safe_url, exc)
        return ExtractResponse(ok=False, url=safe_url, error=str(exc))
