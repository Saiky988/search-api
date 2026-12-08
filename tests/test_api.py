"""Automated unit and API tests for VPS Search Microservice."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
import os
import socket
import unittest
from unittest.mock import patch

os.environ["SEARCH_API_KEY"] = "test-secret-key-123"
os.environ["RATE_LIMIT_RPM"] = "1000"

from fastapi.testclient import TestClient

import main as app_main
from app.cache import BoundedTTLCache
from app.security import validate_public_url
from app.services.vision_search import _parse_bing_html, _parse_bing_knowledge_json


class TestVPSSearchAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app_main.app)
        self.headers = {"x-api-key": "test-secret-key-123"}
        app_main.CACHE.clear()

    def test_health_public(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertIn("uptime_sec", body)

    def test_auth_required_and_bearer_compat(self) -> None:
        resp = self.client.get("/stats")
        self.assertEqual(resp.status_code, 401)

        resp_bad = self.client.get("/stats", headers={"x-api-key": "wrong"})
        self.assertEqual(resp_bad.status_code, 401)

        resp_ok = self.client.get("/stats", headers=self.headers)
        self.assertEqual(resp_ok.status_code, 200)
        self.assertTrue(resp_ok.json()["ok"])

        resp_bearer = self.client.get("/stats", headers={"Authorization": "Bearer test-secret-key-123"})
        self.assertEqual(resp_bearer.status_code, 200)

    def test_ssrf_guard_blocks_private_and_allows_public_domains(self) -> None:
        blocked = [
            "http://127.0.0.1:8090/health",
            "http://localhost/admin",
            "http://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1/internal",
            "http://192.168.1.1/",
            "file:///etc/passwd",
            "ftp://example.com/file.txt",
        ]
        for url in blocked:
            with self.assertRaises(ValueError, msg=f"Should block {url}"):
                validate_public_url(url)

        # Public domain resolving to public IP must be allowed
        public_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("208.80.154.240", 443))]
        public_url = "https://upload.wikimedia.org/wikipedia/commons/a/a8/Tour_Eiffel_Wikimedia_Commons.jpg"
        with patch("app.security.socket.getaddrinfo", return_value=public_dns):
            self.assertEqual(validate_public_url(public_url), public_url)

        # Domain resolving to loopback IP must be blocked (DNS rebinding guard)
        private_dns = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 80))]
        with patch("app.security.socket.getaddrinfo", return_value=private_dns):
            with self.assertRaises(ValueError):
                validate_public_url("http://rebind.example.com/secret")

    def test_cache_eviction_and_hit(self) -> None:
        cache = BoundedTTLCache(max_entries=16, default_ttl_sec=60)
        for i in range(25):
            cache.set(f"k{i}", {"v": i})
        stats = cache.stats()
        self.assertEqual(stats["entries"], 16)
        self.assertIsNone(cache.get("k0"))
        self.assertEqual(cache.get("k24"), {"v": 24})

    def test_search_region_fallback_and_cache(self) -> None:
        calls: list[str] = []

        def fake_call(method_name: str, query: str, **kwargs):
            calls.append(kwargs.get("region", ""))
            if kwargs.get("region") == "vn-vi":
                return []
            return [
                {
                    "title": "FastAPI Docs",
                    "body": "Modern, fast Python web framework.",
                    "href": "https://fastapi.tiangolo.com/",
                }
            ]

        with patch.object(app_main.WEB_SEARCH, "_call_method_safely", side_effect=fake_call):
            r1 = self.client.post("/search", json={"query": "fastapi", "max_results": 3}, headers=self.headers)
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            self.assertTrue(b1["ok"])
            self.assertEqual(b1["region_used"], "wt-wt")
            self.assertFalse(b1["cached"])
            self.assertEqual(len(b1["results"]), 1)
            self.assertEqual(calls, ["vn-vi", "wt-wt"])

            # Second identical call should hit cache without calling upstream
            r2 = self.client.post("/search", json={"query": "fastapi", "max_results": 3}, headers=self.headers)
            b2 = r2.json()
            self.assertTrue(b2["cached"])
            self.assertEqual(len(calls), 2)

    def test_vision_search_timeout_fails_safely(self) -> None:
        async def slow_pipeline(_req):
            await asyncio.sleep(5)

        tiny_img = base64.b64encode(b"\xff\xd8\xff\xe0test").decode("ascii")
        with patch("app.services.vision_search._run_pipeline", side_effect=slow_pipeline):
            with patch("app.services.vision_search.SETTINGS", replace(app_main.SETTINGS, vision_timeout_sec=0.05)):
                resp = self.client.post(
                    "/vision-search",
                    json={"image_base64": tiny_img, "mime_type": "image/jpeg"},
                    headers=self.headers,
                )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertEqual(body["matches"], [])
        self.assertIn("timed out", body["error"].lower())

    def test_bing_parsers(self) -> None:
        sample = {
            "tags": [
                {
                    "displayName": "Eiffel Tower",
                    "actions": [
                        {"actionType": "BestRepresentativeQuery", "displayName": "Eiffel Tower Paris"},
                        {
                            "actionType": "PagesIncluding",
                            "data": {
                                "value": [
                                    {
                                        "name": "Eiffel Tower - Wikipedia",
                                        "hostPageUrl": "https://en.wikipedia.org/wiki/Eiffel_Tower",
                                        "thumbnailUrl": "https://img.example.com/eiffel.jpg",
                                    }
                                ]
                            },
                        },
                    ],
                }
            ]
        }
        best_guess, matches, similar = _parse_bing_knowledge_json(sample, 5)
        self.assertEqual(best_guess[0], "Eiffel Tower Paris")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0].domain, "en.wikipedia.org")
        self.assertEqual(len(similar), 1)

        html_sample = (
            '<script>{"actionType":"BestRepresentativeQuery","displayName":"Tour Eiffel",'
            '"name":"Tour Eiffel Paris","hostPageUrl":"https://fr.wikipedia.org/wiki/Tour_Eiffel"}</script>'
        )
        g2, m2 = _parse_bing_html(html_sample, 5)
        self.assertEqual(g2, ["Tour Eiffel"])
        self.assertEqual(len(m2), 1)
        self.assertEqual(m2[0].domain, "fr.wikipedia.org")

    def test_extract_blocks_ssrf_url(self) -> None:
        resp = self.client.post(
            "/extract",
            json={"url": "http://127.0.0.1:8090/health"},
            headers=self.headers,
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertFalse(body["ok"])
        self.assertIsNotNone(body["error"])


    def test_search_fallback_when_primary_region_raises_no_results(self) -> None:
        calls: list[tuple[str, str]] = []

        def fake_call(method_name: str, query: str, **kwargs):
            calls.append((kwargs.get("region", ""), kwargs.get("backend", "")))
            if kwargs.get("region") == "vn-vi":
                raise RuntimeError("No results found.")
            return [
                {
                    "title": "Genshin Impact Current Banners",
                    "body": "Current Phase 1 & Phase 2 banners.",
                    "href": "https://game8.co/games/Genshin-Impact/archives/297500",
                }
            ]

        with patch.object(app_main.WEB_SEARCH, "_call_method_safely", side_effect=fake_call):
            resp = self.client.post(
                "/search",
                json={"query": "Banner genshin hiện tại", "max_results": 3},
                headers=self.headers,
            )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertTrue(body["ok"])
        self.assertEqual(body["region_used"], "wt-wt")
        self.assertEqual(len(body["results"]), 1)
        self.assertEqual(calls[0][0], "vn-vi")
        self.assertEqual(calls[1][0], "wt-wt")


if __name__ == "__main__":
    unittest.main()
