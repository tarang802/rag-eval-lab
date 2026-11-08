"""Tiny HTTP endpoint: ``/healthz`` and Prometheus text ``/metrics`` for stored runs."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from ragl.metrics import METRICS
from ragl.store import Store


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_metrics(store: Store) -> str:
    runs = store.list_runs()
    lines = [
        "# HELP ragl_runs_total Stored evaluation runs.",
        "# TYPE ragl_runs_total gauge",
        f"ragl_runs_total {len(runs)}",
        "# HELP ragl_run_metric Latest run per name: overall metric estimate.",
        "# TYPE ragl_run_metric gauge",
    ]
    latest: dict[str, dict] = {}
    for run in runs:
        latest[run["name"]] = run  # list_runs is ordered by id, so the last one wins
    for name, run in sorted(latest.items()):
        labels = f'run="{_label(name)}",corpus="{_label(run["corpus_version"])}"'
        for metric in METRICS:
            block = run["metrics"]["overall"][metric]
            if block["n"]:
                lines.append(f'ragl_run_metric{{{labels},metric="{metric}"}} {block["estimate"]:.6f}')
        lines.append(f'ragl_run_unresolvable{{{labels}}} {run["metrics"]["counts"]["unresolvable"]}')
    return "\n".join(lines) + "\n"


def make_handler(open_store: Callable[[], Store]) -> type[BaseHTTPRequestHandler]:
    """Each request opens its own store: SQLite connections cannot cross threads."""

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body: str, content_type: str) -> None:
            data = body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server naming
            if self.path not in ("/healthz", "/metrics"):
                self._send(404, "not found\n", "text/plain")
                return
            try:
                store = open_store()
                body = (
                    json.dumps({"status": "ok", "corpus_versions": len(store.list_versions())})
                    if self.path == "/healthz"
                    else render_metrics(store)
                )
                store.close()
            except Exception as e:  # the store is unreachable
                self._send(503, json.dumps({"status": "error", "detail": str(e)}), "application/json")
                return
            content_type = "application/json" if self.path == "/healthz" else "text/plain; version=0.0.4"
            self._send(200, body, content_type)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def serve(open_store: Callable[[], Store], host: str = "127.0.0.1", port: int = 8088) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(open_store))
    print(f"serving http://{host}:{port}/healthz and /metrics")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
