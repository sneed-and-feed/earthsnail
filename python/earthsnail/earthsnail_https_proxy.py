"""Clean-room CC0-1.0 HTTPS + SQLite WAL ETag/If-Modified-Since 304 Caching Proxy & FDSN Bridge.

Unblocks all TLS-only FDSNWS 1.x providers (`EarthScope`, `USGS`, `ORFEUS`, `GEOFON`,
`INGV`, `IRIS_HTTP` redirect, plus custom `https://` endpoints) while keeping all Rust
crates in `earthsnail` 100% zero-dependency (`#![no_std] + alloc`).

Two usage modes:
  1. Local loopback HTTP/1.1 reverse proxy (`FdsnHttpsProxyServer`) bound to `127.0.0.1`:
     - Point Rust's `FdsnProvider::Custom("http://127.0.0.1:<PORT>")` (single default provider)
       or `FdsnProvider::Custom("http://127.0.0.1:<PORT>/provider/usgs")` (multi-provider)
       at the proxy.
     - Automatically upgrades TLS connections using verified system certificates
       (`ssl.create_default_context()`), performs RFC 9110 conditional GET revalidation
       (`If-None-Match` / `If-Modified-Since` -> `304 Not Modified`), persists bodies in a
       SQLite `WAL` cache, enforces per-host concurrency serialization, and retries transient
       `429/502/503/504` responses with bounded exponential backoff.
  2. Direct Python-to-C-ABI bridge (`FdsnHttpsClient`):
     - Fetches FDSN waveform / StationXML bytes directly over verified HTTPS + SQLite WAL
       304 cache and pipes them straight into `earthsnail.h` (`es_decode_waveforms`,
       `es_parse_stationxml_eval_response`).

Zero third-party dependencies (pure Python standard library).
License: CC0-1.0 (Public Domain)
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import http.server
import json
import pathlib
import random
import socketserver
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union


DEFAULT_USER_AGENT = "EarthSnail-HTTPS-Bridge/0.1 (CC0-1.0)"
TRANSIENT_HTTP_CODES = frozenset((429, 502, 503, 504))

# Mirrors all 7 named FdsnProvider presets in crates/earthsnail-io/src/fdsn.rs
FDSN_PROVIDERS: dict[str, str] = {
    "EARTHSCOPE": "https://service.earthscope.org",
    "IRIS": "https://service.earthscope.org",
    "IRIS_HTTP": "https://service.earthscope.org",
    "USGS": "https://earthquake.usgs.gov",
    "ORFEUS": "https://www.orfeus-eu.org",
    "GEOFON": "https://geofon.gfz-potsdam.de",
    "GFZ": "https://geofon.gfz-potsdam.de",
    "INGV": "https://webservices.ingv.it",
    "ETHZ": "http://arclink.ethz.ch",
    "ETH": "http://arclink.ethz.ch",
}


def resolve_provider_base_url(provider: str) -> str:
    """Resolve a named FDSN provider preset or explicit `http(s)://` URL."""
    s = provider.strip()
    if not s:
        raise ValueError("FDSN provider name or URL must be non-empty")
    if s.startswith(("http://", "https://")):
        return s.rstrip("/")
    key = s.upper()
    if key in FDSN_PROVIDERS:
        return FDSN_PROVIDERS[key]
    raise ValueError(
        f"Unknown FDSN provider {provider!r}; expected one of {sorted(FDSN_PROVIDERS)} or an http(s):// URL"
    )


@dataclasses.dataclass(frozen=True)
class CachedHttpResponse:
    url: str
    status_code: int
    content_type: str
    body: bytes
    etag: Optional[str] = None
    last_modified: Optional[str] = None
    from_cache: bool = False
    revalidated_304: bool = False
    headers: Tuple[Tuple[str, str], ...] = ()


class SqliteHttpCache:
    """Thread-safe SQLite WAL conditional HTTP cache (`ETag` / `If-Modified-Since` / `304`)."""

    def __init__(self, db_path: Union[str, pathlib.Path] = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        if self.db_path != ":memory:":
            pathlib.Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=15.0)
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS http_cache (
                    cache_key TEXT PRIMARY KEY,
                    url TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    content_type TEXT NOT NULL,
                    etag TEXT,
                    last_modified TEXT,
                    body BLOB NOT NULL,
                    fetched_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_http_cache_fetched ON http_cache(fetched_at)"
            )
            self._conn.commit()

    @staticmethod
    def key_for(method: str, url: str) -> str:
        raw = f"{method.upper()}:{url}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def get(self, url: str, method: str = "GET") -> Optional[dict[str, Any]]:
        key = self.key_for(method, url)
        with self._lock:
            row = self._conn.execute(
                """
                SELECT url, status_code, content_type, etag, last_modified, body, fetched_at, hit_count
                FROM http_cache WHERE cache_key = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return {
            "url": row[0],
            "status_code": int(row[1]),
            "content_type": str(row[2]),
            "etag": row[3],
            "last_modified": row[4],
            "body": bytes(row[5]),
            "fetched_at": float(row[6]),
            "hit_count": int(row[7]),
        }

    def put(
        self,
        url: str,
        status_code: int,
        content_type: str,
        body: bytes,
        *,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        method: str = "GET",
        now: Optional[float] = None,
    ) -> None:
        key = self.key_for(method, url)
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO http_cache
                    (cache_key, url, status_code, content_type, etag, last_modified, body, fetched_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(cache_key) DO UPDATE SET
                    url = excluded.url,
                    status_code = excluded.status_code,
                    content_type = excluded.content_type,
                    etag = COALESCE(excluded.etag, http_cache.etag),
                    last_modified = COALESCE(excluded.last_modified, http_cache.last_modified),
                    body = excluded.body,
                    fetched_at = excluded.fetched_at
                """,
                (key, url, int(status_code), content_type, etag, last_modified, sqlite3.Binary(body), ts),
            )
            self._conn.commit()

    def touch_revalidated(
        self,
        url: str,
        *,
        etag: Optional[str] = None,
        last_modified: Optional[str] = None,
        method: str = "GET",
        now: Optional[float] = None,
    ) -> None:
        key = self.key_for(method, url)
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._conn.execute(
                """
                UPDATE http_cache
                SET fetched_at = ?,
                    hit_count = hit_count + 1,
                    etag = COALESCE(?, etag),
                    last_modified = COALESCE(?, last_modified)
                WHERE cache_key = ?
                """,
                (ts, etag, last_modified, key),
            )
            self._conn.commit()

    def stats(self) -> dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*), COALESCE(SUM(LENGTH(body)), 0), COALESCE(SUM(hit_count), 0) FROM http_cache"
            ).fetchone()
        return {
            "entries": int(row[0]) if row else 0,
            "total_bytes": int(row[1]) if row else 0,
            "total_hits": int(row[2]) if row else 0,
            "journal_mode": self.journal_mode(),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ConditionalHttpsFetcher:
    """Verified-TLS HTTPS fetcher with SQLite WAL 304 caching, per-host locks, and backoff."""

    def __init__(
        self,
        *,
        cache: Optional[SqliteHttpCache] = None,
        cache_db_path: Optional[Union[str, pathlib.Path]] = None,
        timeout: float = 20.0,
        max_retries: int = 3,
        ttl_seconds: float = 0.0,
        user_agent: str = DEFAULT_USER_AGENT,
        allow_insecure_tls: bool = False,
        ssl_context: Optional[ssl.SSLContext] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        opener: Optional[Callable[..., Any]] = None,
    ) -> None:
        if cache is not None:
            self.cache = cache
            self._owns_cache = False
        else:
            self.cache = SqliteHttpCache(cache_db_path if cache_db_path is not None else ":memory:")
            self._owns_cache = True
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.ttl_seconds = max(0.0, float(ttl_seconds))
        self.user_agent = user_agent
        self.allow_insecure_tls = bool(allow_insecure_tls)
        if ssl_context is not None:
            self.ssl_context = ssl_context
        elif self.allow_insecure_tls:
            self.ssl_context = ssl._create_unverified_context()
        else:
            self.ssl_context = ssl.create_default_context()
        self._sleep = sleep_fn
        self._custom_opener = opener
        self._direct_opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=self.ssl_context),
        )
        self._env_opener = urllib.request.build_opener(
            urllib.request.HTTPSHandler(context=self.ssl_context),
        )

        self._host_locks_guard = threading.Lock()
        self._host_locks: dict[str, threading.Lock] = {}

        self._metrics_lock = threading.Lock()
        self.metrics: dict[str, int] = {
            "requests": 0,
            "cache_hits": 0,
            "revalidated_304": 0,
            "upstream_fetches": 0,
            "retries": 0,
        }

    def _lock_for_host(self, url: str) -> threading.Lock:
        host = (urllib.parse.urlsplit(url).hostname or "default").lower()
        with self._host_locks_guard:
            lk = self._host_locks.get(host)
            if lk is None:
                lk = threading.Lock()
                self._host_locks[host] = lk
            return lk

    def _inc(self, name: str) -> None:
        with self._metrics_lock:
            self.metrics[name] = self.metrics.get(name, 0) + 1

    def _open_request(self, req: urllib.request.Request) -> Any:
        if self._custom_opener is not None:
            return self._custom_opener(req, context=self.ssl_context, timeout=self.timeout)
        host = (urllib.parse.urlsplit(req.full_url).hostname or "").lower()
        if host in ("127.0.0.1", "localhost", "::1"):
            return self._direct_opener.open(req, timeout=self.timeout)
        return self._env_opener.open(req, timeout=self.timeout)

    def fetch(
        self,
        url: str,
        *,
        method: str = "GET",
        body: Optional[bytes] = None,
        headers: Optional[Mapping[str, str]] = None,
        bypass_cache: bool = False,
    ) -> CachedHttpResponse:
        method_u = method.upper()
        self._inc("requests")

        cached = None
        if method_u == "GET" and not bypass_cache:
            cached = self.cache.get(url, method="GET")
            if cached is not None and self.ttl_seconds > 0.0:
                if (time.time() - cached["fetched_at"]) < self.ttl_seconds:
                    self._inc("cache_hits")
                    self.cache.touch_revalidated(url, method="GET")
                    return CachedHttpResponse(
                        url=url,
                        status_code=cached["status_code"],
                        content_type=cached["content_type"],
                        body=cached["body"],
                        etag=cached["etag"],
                        last_modified=cached["last_modified"],
                        from_cache=True,
                        revalidated_304=False,
                    )

        req_headers: dict[str, str] = {"User-Agent": self.user_agent, "Accept": "*/*"}
        if headers:
            for k, v in headers.items():
                kl = k.lower()
                if kl not in ("host", "connection", "content-length"):
                    req_headers[k] = v

        if method_u == "GET" and cached is not None and not bypass_cache:
            if cached.get("etag") and "If-None-Match" not in req_headers:
                req_headers["If-None-Match"] = str(cached["etag"])
            if cached.get("last_modified") and "If-Modified-Since" not in req_headers:
                req_headers["If-Modified-Since"] = str(cached["last_modified"])

        host_lock = self._lock_for_host(url)
        last_exc: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=req_headers, method=method_u)
            try:
                with host_lock:
                    with self._open_request(req) as resp:
                        status = int(getattr(resp, "status", resp.getcode()))
                        resp_hdrs = resp.headers
                        ctype = resp_hdrs.get("Content-Type", "application/octet-stream") if resp_hdrs else "application/octet-stream"
                        etag = resp_hdrs.get("ETag") if resp_hdrs else None
                        last_mod = resp_hdrs.get("Last-Modified") if resp_hdrs else None
                        payload = resp.read()
                        hdr_items = tuple(resp_hdrs.items()) if resp_hdrs else ()

                if status in TRANSIENT_HTTP_CODES:
                    raise urllib.error.HTTPError(url, status, "Transient upstream error", resp_hdrs, None)

                self._inc("upstream_fetches")
                if method_u == "GET" and status == 200 and not bypass_cache:
                    self.cache.put(
                        url,
                        status,
                        ctype,
                        payload,
                        etag=etag,
                        last_modified=last_mod,
                        method="GET",
                    )
                return CachedHttpResponse(
                    url=url,
                    status_code=status,
                    content_type=ctype,
                    body=payload,
                    etag=etag,
                    last_modified=last_mod,
                    from_cache=False,
                    revalidated_304=False,
                    headers=hdr_items,
                )
            except urllib.error.HTTPError as e:
                if e.code == 304 and cached is not None:
                    new_etag = e.headers.get("ETag") if e.headers else None
                    new_lm = e.headers.get("Last-Modified") if e.headers else None
                    self.cache.touch_revalidated(url, etag=new_etag, last_modified=new_lm, method="GET")
                    self._inc("cache_hits")
                    self._inc("revalidated_304")
                    return CachedHttpResponse(
                        url=url,
                        status_code=cached["status_code"],
                        content_type=cached["content_type"],
                        body=cached["body"],
                        etag=new_etag or cached["etag"],
                        last_modified=new_lm or cached["last_modified"],
                        from_cache=True,
                        revalidated_304=True,
                    )
                if e.code in TRANSIENT_HTTP_CODES and attempt < self.max_retries:
                    last_exc = e
                    self._inc("retries")
                    delay = 0.25 * (2**attempt) + random.uniform(0.0, 0.25)
                    self._sleep(delay)
                    continue
                err_body = b""
                try:
                    if e.fp is not None:
                        err_body = e.read()
                except Exception:
                    pass
                ctype = e.headers.get("Content-Type", "text/plain; charset=utf-8") if e.headers else "text/plain; charset=utf-8"
                return CachedHttpResponse(
                    url=url,
                    status_code=int(e.code),
                    content_type=ctype,
                    body=err_body,
                    from_cache=False,
                    revalidated_304=False,
                )
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                last_exc = e
                if attempt < self.max_retries:
                    self._inc("retries")
                    delay = 0.25 * (2**attempt) + random.uniform(0.0, 0.25)
                    self._sleep(delay)
                    continue
                raise RuntimeError(f"Upstream HTTPS request failed for {url} after {self.max_retries} retries: {last_exc}") from e

        raise RuntimeError(f"Upstream HTTPS request failed for {url}: {last_exc}")

    def close(self) -> None:
        if self._owns_cache:
            self.cache.close()


class _ThreadingLoopbackServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class FdsnHttpsProxyServer:
    """Local `127.0.0.1` HTTP/1.1 -> HTTPS + SQLite WAL 304 reverse proxy for FDSNWS clients.

    Compatible directly with Rust's `earthsnail_io::FdsnProvider::Custom("http://127.0.0.1:PORT")`
    (single default upstream) OR `FdsnProvider::Custom("http://127.0.0.1:PORT/provider/usgs")`
    (multi-provider routing over a single local port).
    """

    def __init__(
        self,
        default_provider: str = "EARTHSCOPE",
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        cache_db_path: Optional[Union[str, pathlib.Path]] = None,
        fetcher: Optional[ConditionalHttpsFetcher] = None,
        provider_overrides: Optional[Mapping[str, str]] = None,
        timeout: float = 20.0,
        ttl_seconds: float = 0.0,
        allow_insecure_tls: bool = False,
    ) -> None:
        if host not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError(f"FdsnHttpsProxyServer must bind to loopback only (got {host!r})")
        self.host = host
        self.provider_map: dict[str, str] = dict(FDSN_PROVIDERS)
        if provider_overrides:
            for k, v in provider_overrides.items():
                self.provider_map[k.strip().upper()] = v.rstrip("/")
        self.default_upstream = self._resolve_upstream(default_provider)
        if fetcher is not None:
            self.fetcher = fetcher
            self._owns_fetcher = False
        else:
            self.fetcher = ConditionalHttpsFetcher(
                cache_db_path=cache_db_path,
                timeout=timeout,
                ttl_seconds=ttl_seconds,
                allow_insecure_tls=allow_insecure_tls,
            )
            self._owns_fetcher = True

        self._server = _ThreadingLoopbackServer((self.host, int(port)), self._make_handler())
        self.port: int = int(self._server.server_address[1])
        self._thread: Optional[threading.Thread] = None

    def _resolve_upstream(self, name_or_url: str) -> str:
        s = name_or_url.strip()
        if s.startswith(("http://", "https://")):
            return s.rstrip("/")
        key = s.upper()
        if key in self.provider_map:
            return self.provider_map[key]
        return resolve_provider_base_url(s)

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def provider_url(self, provider_name: str) -> str:
        """Return a `FdsnProvider::Custom(...)` base URL routed to `provider_name` via this proxy."""
        key = provider_name.strip().lower()
        self._resolve_upstream(key)
        return f"{self.base_url}/provider/{key}"

    def _resolve_target_url(self, request_path: str) -> Optional[str]:
        # Route `/provider/<NAME>/<rest>` to the corresponding FDSN datacenter
        if request_path.startswith("/provider/"):
            rest = request_path[len("/provider/") :]
            if "/" in rest:
                prov, tail = rest.split("/", 1)
                upstream = self._resolve_upstream(prov)
                return f"{upstream}/{tail}"
            upstream = self._resolve_upstream(rest)
            return upstream
        return f"{self.default_upstream}{request_path}"

    def _make_handler(self) -> type[http.server.BaseHTTPRequestHandler]:
        proxy = self

        class _ProxyHandler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(raw)

            def _handle_proxy(self, method: str) -> None:
                if method == "GET" and self.path in ("/health", "/_health"):
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "default_upstream": proxy.default_upstream,
                            "providers": sorted(proxy.provider_map.keys()),
                            "cache": proxy.fetcher.cache.stats(),
                            "metrics": dict(proxy.fetcher.metrics),
                        },
                    )
                    return

                try:
                    target_url = proxy._resolve_target_url(self.path)
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

                if target_url is None:
                    self._send_json(404, {"error": "unknown route"})
                    return

                body: Optional[bytes] = None
                if method == "POST":
                    clen = int(self.headers.get("Content-Length", "0"))
                    body = self.rfile.read(clen) if clen > 0 else b""

                fwd_headers: dict[str, str] = {}
                if "Content-Type" in self.headers:
                    fwd_headers["Content-Type"] = self.headers["Content-Type"]
                if "Accept" in self.headers:
                    fwd_headers["Accept"] = self.headers["Accept"]

                try:
                    resp = proxy.fetcher.fetch(target_url, method=method, body=body, headers=fwd_headers)
                except Exception as exc:
                    self._send_json(502, {"error": f"Upstream fetch failed: {exc}", "target_url": target_url})
                    return

                self.send_response(resp.status_code)
                self.send_header("Content-Type", resp.content_type)
                self.send_header("Content-Length", str(len(resp.body)))
                if resp.etag:
                    self.send_header("ETag", resp.etag)
                if resp.last_modified:
                    self.send_header("Last-Modified", resp.last_modified)
                cache_hdr = (
                    "REVALIDATED-304"
                    if resp.revalidated_304
                    else ("HIT" if resp.from_cache else "MISS")
                )
                self.send_header("X-EarthSnail-Cache", cache_hdr)
                self.send_header("Connection", "close")
                self.end_headers()
                if resp.body:
                    self.wfile.write(resp.body)

            def do_GET(self) -> None:
                self._handle_proxy("GET")

            def do_POST(self) -> None:
                self._handle_proxy("POST")

        return _ProxyHandler

    def start(self) -> "FdsnHttpsProxyServer":
        if self._thread is not None and self._thread.is_alive():
            return self
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
            name=f"earthsnail-https-proxy-{self.port}",
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        try:
            self._server.shutdown()
            self._server.server_close()
        except Exception:
            pass
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._owns_fetcher:
            self.fetcher.close()

    def __enter__(self) -> "FdsnHttpsProxyServer":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


class FdsnHttpsClient:
    """Direct Python FDSNWS HTTPS client piping fetched bytes straight into `earthsnail.h`."""

    def __init__(
        self,
        provider: str = "EARTHSCOPE",
        *,
        cache_db_path: Optional[Union[str, pathlib.Path]] = None,
        fetcher: Optional[ConditionalHttpsFetcher] = None,
        lib: Optional[Any] = None,
        timeout: float = 20.0,
        ttl_seconds: float = 0.0,
        allow_insecure_tls: bool = False,
    ) -> None:
        self.base_url = resolve_provider_base_url(provider)
        if fetcher is not None:
            self.fetcher = fetcher
            self._owns_fetcher = False
        else:
            self.fetcher = ConditionalHttpsFetcher(
                cache_db_path=cache_db_path,
                timeout=timeout,
                ttl_seconds=ttl_seconds,
                allow_insecure_tls=allow_insecure_tls,
            )
            self._owns_fetcher = True
        self._lib = lib

    def _get_lib(self) -> Any:
        if self._lib is None:
            from . import get_default_lib

            self._lib = get_default_lib()
        return self._lib

    def build_dataselect_url(
        self,
        network: str,
        station: str,
        location: str,
        channel: str,
        starttime: str,
        endtime: str,
        **extra_params: str,
    ) -> str:
        params: dict[str, str] = {
            "network": network,
            "station": station,
            "location": location if location else "--",
            "channel": channel,
            "starttime": starttime,
            "endtime": endtime,
        }
        params.update(extra_params)
        return f"{self.base_url}/fdsnws/dataselect/1/query?{urllib.parse.urlencode(params)}"

    def build_station_url(
        self,
        network: str,
        station: str,
        location: str = "*",
        channel: str = "*",
        level: str = "response",
        **extra_params: str,
    ) -> str:
        params: dict[str, str] = {
            "network": network,
            "station": station,
            "location": location,
            "channel": channel,
            "level": level,
        }
        params.update(extra_params)
        return f"{self.base_url}/fdsnws/station/1/query?{urllib.parse.urlencode(params)}"

    def get_waveforms(
        self,
        network: str,
        station: str,
        location: str,
        channel: str,
        starttime: str,
        endtime: str,
        **extra_params: str,
    ) -> Tuple[list[Any], CachedHttpResponse]:
        """Fetch waveforms over verified HTTPS + 304 WAL cache and decode via `es_decode_waveforms`."""
        url = self.build_dataselect_url(network, station, location, channel, starttime, endtime, **extra_params)
        resp = self.fetcher.fetch(url)
        if resp.status_code == 204 or not resp.body:
            return [], resp
        if resp.status_code != 200:
            raise RuntimeError(f"FDSNWS dataselect returned HTTP {resp.status_code}: {resp.body[:200]!r}")
        traces = self._get_lib().read_waveforms(resp.body)
        return traces, resp

    def get_stationxml_response(
        self,
        network: str,
        station: str,
        freqs_hz: Sequence[float],
        *,
        location: str = "*",
        channel: str = "*",
        target_unit: str = "VEL",
        epoch_s: int = 0,
        **extra_params: str,
    ) -> Tuple[Any, CachedHttpResponse]:
        """Fetch FDSN StationXML over verified HTTPS + 304 WAL cache and evaluate via `es_parse_stationxml_eval_response`."""
        url = self.build_station_url(network, station, location=location, channel=channel, level="response", **extra_params)
        resp = self.fetcher.fetch(url)
        if resp.status_code != 200:
            raise RuntimeError(f"FDSNWS station returned HTTP {resp.status_code}: {resp.body[:200]!r}")
        chan_sel = "" if "*" in channel or "?" in channel else channel
        res = self._get_lib().parse_stationxml_eval_response(
            resp.body, freqs_hz, channel=chan_sel, epoch_s=epoch_s, target_unit=target_unit
        )
        return res, resp

    def close(self) -> None:
        if self._owns_fetcher:
            self.fetcher.close()

    def __enter__(self) -> "FdsnHttpsClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="EarthSnail local HTTP/1.1 -> HTTPS + SQLite WAL 304 caching proxy for FDSNWS 1.x"
    )
    parser.add_argument("--provider", default="EARTHSCOPE", help="Default FDSN provider preset or https:// base URL")
    parser.add_argument("--port", type=int, default=8765, help="Local loopback port on 127.0.0.1 (0 for ephemeral)")
    parser.add_argument("--cache-db", default="earthsnail_fdsn_cache.sqlite3", help="SQLite WAL cache database path")
    parser.add_argument("--ttl", type=float, default=0.0, help="Optional fresh-hit TTL seconds before conditional 304 check")
    args = parser.parse_args(argv)

    proxy = FdsnHttpsProxyServer(
        default_provider=args.provider,
        host="127.0.0.1",
        port=args.port,
        cache_db_path=args.cache_db,
        ttl_seconds=args.ttl,
    )
    proxy.start()
    print(f"EarthSnail HTTPS/304 FDSN proxy listening on {proxy.base_url} -> {proxy.default_upstream}")
    print(f"Multi-provider route example: {proxy.provider_url('usgs')}")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        proxy.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
