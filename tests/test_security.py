"""Tests for the browser-forgery guards and network-path checks in app.py."""

import unittest

from app import _gguf_tools, _model_path, app


class LocalRequestGuardTests(unittest.TestCase):
    """Verify that only same-origin, localhost, JSON requests reach the API."""

    def setUp(self) -> None:
        """Create a Flask test client (its default Host is ``localhost``)."""
        self.client = app.test_client()
        # A model path that cannot exist, so /api/estimate fails *inside* the
        # route with 400 when a request gets past the guard.
        self.body = {"model_path": "Z:/lorain-guard-probe", "local_files_only": True}

    def test_same_origin_json_request_passes_the_guard(self) -> None:
        """A normal UI request reaches the route (400 = route-level validation)."""
        response = self.client.post(
            "/api/estimate",
            json=self.body,
            headers={"Origin": "http://localhost", "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("Model folder does not exist", response.get_json()["error"])

    def test_dns_rebinding_host_is_refused(self) -> None:
        """A foreign Host header is refused on reads and writes alike."""
        for method in (self.client.get, self.client.post):
            response = method("/api/telemetry", headers={"Host": "attacker.example:5000"})
            self.assertEqual(response.status_code, 403)

    def test_local_host_spellings_are_accepted(self) -> None:
        """127.0.0.1, localhost, and [::1] with any port are local."""
        for host in ("127.0.0.1:5000", "localhost:5000", "[::1]:5000", "localhost"):
            response = self.client.get("/api/telemetry", headers={"Host": host})
            self.assertEqual(response.status_code, 200, host)

    def test_text_plain_post_is_refused(self) -> None:
        """A text/plain body (which skips CORS preflight) gets 415."""
        response = self.client.post(
            "/api/estimate", data='{"model_path": "x"}', content_type="text/plain"
        )
        self.assertEqual(response.status_code, 415)

    def test_foreign_or_null_origin_is_refused(self) -> None:
        """Origins other than this server, including 'null', get 403."""
        for origin in ("https://evil.example", "http://localhost:3000", "null"):
            response = self.client.post(
                "/api/estimate", json=self.body, headers={"Origin": origin}
            )
            self.assertEqual(response.status_code, 403, origin)

    def test_cross_site_fetch_metadata_is_refused(self) -> None:
        """Browser fetch-metadata marking a cross-site request gets 403."""
        for value in ("cross-site", "same-site"):
            response = self.client.post(
                "/api/estimate", json=self.body, headers={"Sec-Fetch-Site": value}
            )
            self.assertEqual(response.status_code, 403, value)


class NetworkPathTests(unittest.TestCase):
    """Verify UNC/network-share paths are rejected before any file access."""

    def test_model_path_rejects_unc_shares(self) -> None:
        """Both backslash and forward-slash UNC spellings are refused."""
        for raw in (r"\\attacker\share\model", "//attacker/share/model"):
            with self.assertRaisesRegex(ValueError, "network share"):
                _model_path({"model_path": raw, "local_files_only": False})

    def test_llama_cpp_path_rejects_unc_shares(self) -> None:
        """The executed converter can never come from a network share."""
        with self.assertRaisesRegex(ValueError, "network share"):
            _gguf_tools(r"\\attacker\share\llama.cpp", ["F16"])

    def test_export_route_rejects_unc_path_end_to_end(self) -> None:
        """The GGUF export route reports the network-share error as a 4xx."""
        response = app.test_client().post(
            "/api/export/gguf",
            json={
                "export_name": "probe",
                "quantizations": ["F16"],
                "llama_cpp_path": r"\\attacker\share\llama.cpp",
            },
        )
        self.assertGreaterEqual(response.status_code, 400)
        self.assertLess(response.status_code, 500)
        self.assertIn("network share", response.get_json()["error"])


if __name__ == "__main__":
    unittest.main()
