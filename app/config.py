"""Environment-backed configuration with bounded limits."""

from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def _get_int(name: str, default: int, minimum: int = 1, maximum: int = 100_000) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _get_float(name: str, default: float, minimum: float = 0.5, maximum: float = 120.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    api_key: str
    default_region: str
    fallback_region: str
    search_timeout_sec: float
    vision_timeout_sec: float
    extract_timeout_sec: float
    max_results_cap: int
    max_extract_chars: int
    max_image_bytes: int
    max_concurrent_upstream: int
    cache_max_entries: int
    cache_ttl_sec: int
    rate_limit_rpm: int
    rate_limit_max_buckets: int
    upstream_proxy: str | None
    cors_origins: tuple[str, ...]
    enable_docs: bool
    log_level: str


def load_settings() -> Settings:
    raw_origins = os.getenv("CORS_ORIGINS", "*").strip()
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip()) or ("*",)
    proxy = (os.getenv("UPSTREAM_PROXY") or os.getenv("DDGS_PROXY") or "").strip() or None

    return Settings(
        host=os.getenv("HOST", "0.0.0.0").strip() or "0.0.0.0",
        port=_get_int("PORT", 8090, 1, 65535),
        api_key=os.getenv("SEARCH_API_KEY", "").strip(),
        default_region=os.getenv("DEFAULT_REGION", "vn-vi").strip() or "vn-vi",
        fallback_region=os.getenv("FALLBACK_REGION", "wt-wt").strip() or "wt-wt",
        search_timeout_sec=_get_float("SEARCH_TIMEOUT_SEC", 10.0, 2.0, 60.0),
        vision_timeout_sec=_get_float("VISION_TIMEOUT_SEC", 10.0, 2.0, 30.0),
        extract_timeout_sec=_get_float("EXTRACT_TIMEOUT_SEC", 10.0, 2.0, 30.0),
        max_results_cap=_get_int("MAX_RESULTS_CAP", 20, 1, 50),
        max_extract_chars=_get_int("MAX_EXTRACT_CHARS", 12000, 500, 50000),
        max_image_bytes=_get_int("MAX_IMAGE_BYTES", 10 * 1024 * 1024, 65536, 25 * 1024 * 1024),
        max_concurrent_upstream=_get_int("MAX_CONCURRENT_UPSTREAM", 12, 1, 100),
        cache_max_entries=_get_int("CACHE_MAX_ENTRIES", 512, 16, 10000),
        cache_ttl_sec=_get_int("CACHE_TTL_SEC", 300, 10, 86400),
        rate_limit_rpm=_get_int("RATE_LIMIT_RPM", 120, 5, 10000),
        rate_limit_max_buckets=_get_int("RATE_LIMIT_MAX_BUCKETS", 1024, 32, 50000),
        upstream_proxy=proxy,
        cors_origins=origins,
        enable_docs=_get_bool("ENABLE_DOCS", True),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
    )


SETTINGS = load_settings()
