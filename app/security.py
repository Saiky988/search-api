"""API key authentication, bounded rate limiting, and SSRF protection."""

from __future__ import annotations

import hmac
import ipaddress
import socket
import time
from collections import OrderedDict, deque
from threading import Lock
from urllib.parse import urlparse

from fastapi import Header, HTTPException, Request, status

from app.config import SETTINGS

ALLOWED_SCHEMES = {"http", "https"}
BLOCKED_HOSTNAMES = {
    "localhost",
    "localhost.localdomain",
    "metadata.google.internal",
    "metadata",
    "instance-data",
}


class BoundedRateLimiter:
    """Sliding-window per-client rate limiter with bounded bucket memory."""

    def __init__(self, max_requests_per_min: int = 120, max_buckets: int = 1024) -> None:
        self._limit = max(1, max_requests_per_min)
        self._window = 60.0
        self._max_buckets = max(32, max_buckets)
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = Lock()
        self.total_blocked = 0

    def check(self, key: str) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            else:
                self._buckets.move_to_end(key)

            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._limit:
                self.total_blocked += 1
                retry_after = max(1, int(self._window - (now - bucket[0])))
                return False, retry_after

            bucket.append(now)
            while len(self._buckets) > self._max_buckets:
                self._buckets.popitem(last=False)

            return True, 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "active_buckets": len(self._buckets),
                "max_buckets": self._max_buckets,
                "limit_rpm": self._limit,
                "total_blocked": self.total_blocked,
            }


RATE_LIMITER = BoundedRateLimiter(
    max_requests_per_min=SETTINGS.rate_limit_rpm,
    max_buckets=SETTINGS.rate_limit_max_buckets,
)


def verify_api_key(
    request: Request,
    x_api_key: str | None = Header(default=None, alias="x-api-key"),
    authorization: str | None = Header(default=None, alias="authorization"),
) -> str:
    """Verify x-api-key (or Bearer token fallback) and apply per-client rate limit."""
    expected = SETTINGS.api_key
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="SEARCH_API_KEY is not configured on the server.",
        )

    provided = (x_api_key or "").strip()
    if not provided and authorization:
        parts = authorization.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing x-api-key header.",
        )

    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = RATE_LIMITER.check(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )

    return provided


def _is_forbidden_ip_obj(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    return _is_forbidden_ip_obj(ip)


def validate_public_url(url: str) -> str:
    """Validate URL scheme and reject private/loopback/metadata targets (SSRF guard)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ALLOWED_SCHEMES or not parsed.hostname:
        raise ValueError("URL must use http or https with a valid hostname.")

    host = parsed.hostname.lower().strip(".")
    if host in BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        raise ValueError("Target hostname is not allowed.")

    # Direct IP literal check (only reject if host actually IS a literal IP address)
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None

    if literal_ip is not None:
        if _is_forbidden_ip_obj(literal_ip):
            raise ValueError("Target IP address is not publicly routable.")
        return cleaned

    # DNS resolution check for domain hostnames
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise ValueError("Unable to resolve target hostname.") from exc

    if not infos:
        raise ValueError("Unable to resolve target hostname.")

    for info in infos:
        addr = info[4][0]
        if _is_forbidden_ip(addr):
            raise ValueError("Resolved target IP address is not publicly routable.")

    return cleaned
