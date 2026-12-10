"""Tests for the clean-room CC0-1.0 EarthSnail HTTPS + SQLite WAL 304 proxy & FDSN bridge.

License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import http.server
import json
import pathlib
import socketserver
import ssl
import sys
import tempfile
import threading
import time
import unittest
import urllib.request

_PY_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

import earthsnail as es  # noqa: E402
from earthsnail.earthsnail_https_proxy import (  # noqa: E402
    FDSN_PROVIDERS,
    ConditionalHttpsFetcher,
    FdsnHttpsClient,
    FdsnHttpsProxyServer,
    SqliteHttpCache,
    resolve_provider_base_url,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
FIXTURES_IO = REPO_ROOT / "tests" / "fixtures" / "io"


class _ThreadedHttpServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_mock_fdsn_upstream(mseed_bytes: bytes, stationxml_bytes: bytes):
    state = {
        "dataselect_hits": 0,
        "dataselect_304": 0,
        "station_hits": 0,
        "post_hits": 0,
        "flaky_attempts": 0,
        "in_flight": 0,
        "max_concurrent": 0,
        "lock": threading.Lock(),
    }
    etag_wf = '"wf-steim2-v1"'
    last_mod_wf = "Wed, 01 Jan 2025 00:00:00 GMT"

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):  # noqa: A002
            return

        def _send(self, code: int, body: bytes, ctype: str = "application/octet-stream", extra_hdrs=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if extra_hdrs:
                for k, v in extra_hdrs.items():
                    self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_GET(self):
            with state["lock"]:
                state["in_flight"] += 1
                state["max_concurrent"] = max(state["max_concurrent"], state["in_flight"])
            try:
                if self.path.startswith("/fdsnws/dataselect/1/query"):
                    if "nodata=1" in self.path:
                        self._send(204, b"", "text/plain")
                        return
                    if "slow=1" in self.path:
                        time.sleep(0.06)
                    inm = self.headers.get("If-None-Match")
                    ims = self.headers.get("If-Modified-Since")
                    if inm == etag_wf or ims == last_mod_wf:
                        with state["lock"]:
                            state["dataselect_304"] += 1
                        self._send(
                            304,
                            b"",
                            "application/vnd.fdsn.mseed",
                            {"ETag": etag_wf, "Last-Modified": last_mod_wf},
                        )
                        return
                    with state["lock"]:
                        state["dataselect_hits"] += 1
                    self._send(
                        200,
                        mseed_bytes,
                        "application/vnd.fdsn.mseed",
                        {"ETag": etag_wf, "Last-Modified": last_mod_wf},
                    )
                    return

                if self.path.startswith("/fdsnws/station/1/query"):
                    with state["lock"]:
                        state["station_hits"] += 1
                    self._send(200, stationxml_bytes, "application/xml", {"ETag": '"sta-v1"'})
                    return

                if self.path.startswith("/flaky"):
                    with state["lock"]:
                        state["flaky_attempts"] += 1
                        attempt = state["flaky_attempts"]
                    if attempt == 1:
                        self._send(503, b"Service Unavailable", "text/plain")
                    else:
                        self._send(200, b"recovered-ok", "text/plain")
                    return

                self._send(404, b"not found", "text/plain")
            finally:
                with state["lock"]:
                    state["in_flight"] -= 1

        def do_POST(self):
            clen = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(clen) if clen > 0 else b""
            with state["lock"]:
                state["post_hits"] += 1
            self._send(200, mseed_bytes, "application/vnd.fdsn.mseed")

    srv = _ThreadedHttpServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return srv, t, f"http://127.0.0.1:{port}", state


class EarthSnailHttpsProxyTest(unittest.TestCase):
    def test_all_fdsn_presets_and_verified_tls_default(self) -> None:
        for preset in ("EARTHSCOPE", "IRIS", "IRIS_HTTP", "USGS", "ORFEUS", "GEOFON", "INGV", "ETHZ"):
            assert preset in FDSN_PROVIDERS
            url = resolve_provider_base_url(preset)
            assert url.startswith(("http://", "https://"))

        fetcher_default = ConditionalHttpsFetcher()
        try:
            assert fetcher_default.ssl_context.verify_mode == ssl.CERT_REQUIRED
        finally:
            fetcher_default.close()

        fetcher_insecure = ConditionalHttpsFetcher(allow_insecure_tls=True)
        try:
            assert fetcher_insecure.ssl_context.verify_mode == ssl.CERT_NONE
        finally:
            fetcher_insecure.close()

    def test_sqlite_wal_cache_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            db_path = tmp_path / "fdsn_cache.sqlite3"
            cache = SqliteHttpCache(db_path)
            try:
                assert cache.journal_mode() == "wal"
                cache.put(
                    "https://service.earthscope.org/fdsnws/dataselect/1/query?network=IU",
                    200,
                    "application/vnd.fdsn.mseed",
                    b"payload-123",
                    etag='"abc"',
                    last_modified="Wed, 01 Jan 2025 00:00:00 GMT",
                )
            finally:
                cache.close()

            cache2 = SqliteHttpCache(db_path)
            try:
                assert cache2.journal_mode() == "wal"
                row = cache2.get("https://service.earthscope.org/fdsnws/dataselect/1/query?network=IU")
                assert row is not None
                assert row["body"] == b"payload-123"
                assert row["etag"] == '"abc"'
            finally:
                cache2.close()

    def test_proxy_end_to_end_304_revalidation_post_retry_and_ffi_decode(self) -> None:
        samples = [float((i * 11 - (i % 6) * 23) + 500) for i in range(160)]
        mseed_bytes = es.encode_mseed2_steim2(samples, 20.0, channel="IU.ANMO.00.BHZ")
        stationxml_bytes = (FIXTURES_IO / "iu_anmo_bhz.xml").read_bytes()

        with tempfile.TemporaryDirectory() as td:
            tmp_path = pathlib.Path(td)
            upstream_srv, upstream_thread, upstream_url, state = _start_mock_fdsn_upstream(
                mseed_bytes, stationxml_bytes
            )
            db_path = tmp_path / "proxy_cache.sqlite3"
            direct_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            fetcher = ConditionalHttpsFetcher(cache_db_path=db_path, sleep_fn=lambda _s: None)
            try:
                with FdsnHttpsProxyServer(
                    default_provider=upstream_url,
                    cache_db_path=db_path,
                    fetcher=fetcher,
                    provider_overrides={"EARTHSCOPE": upstream_url, "USGS": upstream_url},
                ) as proxy:
                    # 1. Default route GET (MISS -> cached in SQLite WAL)
                    q_url = f"{proxy.base_url}/fdsnws/dataselect/1/query?network=IU&station=ANMO&channel=BHZ"
                    with direct_opener.open(q_url, timeout=5) as r1:
                        assert r1.status == 200
                        assert r1.headers.get("X-EarthSnail-Cache") == "MISS"
                        b1 = r1.read()
                    traces1 = es.read_waveforms(b1)
                    assert len(traces1) == 1
                    assert list(traces1[0].samples) == samples
                    assert state["dataselect_hits"] == 1
                    assert state["dataselect_304"] == 0

                    # 2. Second GET triggers conditional ETag/If-Modified-Since -> upstream 304 -> cached 200 payload!
                    with direct_opener.open(q_url, timeout=5) as r2:
                        assert r2.status == 200
                        assert r2.headers.get("X-EarthSnail-Cache") == "REVALIDATED-304"
                        b2 = r2.read()
                    assert b2 == b1
                    assert state["dataselect_hits"] == 1
                    assert state["dataselect_304"] == 1

                    # 3. Multi-provider route `/provider/usgs/...` works cleanly
                    usgs_url = f"{proxy.provider_url('usgs')}/fdsnws/station/1/query?network=IU&station=ANMO"
                    with direct_opener.open(usgs_url, timeout=5) as rs:
                        assert rs.status == 200
                        xml_body = rs.read()
                    parsed = es.parse_stationxml_eval_response(xml_body, [0.5, 1.0], channel="IU.ANMO.00.BHZ")
                    assert len(parsed.response) == 2

                    # 4. Bulk POST forwarding
                    post_req = urllib.request.Request(
                        f"{proxy.base_url}/fdsnws/dataselect/1/query",
                        data=b"IU ANMO 00 BHZ 2020-01-01T00:00:00 2020-01-01T00:01:00\n",
                        headers={"Content-Type": "text/plain"},
                        method="POST",
                    )
                    with direct_opener.open(post_req, timeout=5) as rp:
                        assert rp.status == 200
                        assert len(es.read_waveforms(rp.read())) == 1
                    assert state["post_hits"] == 1

                    # 5. Transient 503 retries and recovers
                    with direct_opener.open(f"{proxy.base_url}/flaky", timeout=5) as rf:
                        assert rf.status == 200
                        assert rf.read() == b"recovered-ok"
                    assert state["flaky_attempts"] == 2

                    # 6. /health endpoint reports WAL & 304 metrics
                    with direct_opener.open(f"{proxy.base_url}/health", timeout=5) as rh:
                        health = json.loads(rh.read().decode("utf-8"))
                    assert health["status"] == "ok"
                    assert health["cache"]["journal_mode"] == "wal"
                    assert health["metrics"]["revalidated_304"] >= 1

                # 7. Direct Python FdsnHttpsClient piping straight into earthsnail.h + per-host lock check
                with FdsnHttpsClient(upstream_url, cache_db_path=tmp_path / "direct_client.sqlite3") as client:
                    tr1, resp1 = client.get_waveforms(
                        "IU", "ANMO", "00", "BHZ", "2020-01-01T00:00:00", "2020-01-01T00:00:10"
                    )
                    assert resp1.status_code == 200 and not resp1.revalidated_304
                    assert list(tr1[0].samples) == samples

                    tr2, resp2 = client.get_waveforms(
                        "IU", "ANMO", "00", "BHZ", "2020-01-01T00:00:00", "2020-01-01T00:00:10"
                    )
                    assert resp2.status_code == 200 and resp2.revalidated_304 and resp2.from_cache
                    assert list(tr2[0].samples) == samples

                    # Verify per-host lock serializes concurrent fetches to the same host
                    state["max_concurrent"] = 0
                    threads = [
                        threading.Thread(
                            target=lambda i=i: client.fetcher.fetch(
                                f"{upstream_url}/fdsnws/dataselect/1/query?slow=1&i={i}", bypass_cache=True
                            )
                        )
                        for i in range(4)
                    ]
                    for th in threads:
                        th.start()
                    for th in threads:
                        th.join()
                    assert state["max_concurrent"] == 1
            finally:
                fetcher.close()
                upstream_srv.shutdown()
                upstream_srv.server_close()
                upstream_thread.join(timeout=3.0)


if __name__ == "__main__":
    unittest.main()
