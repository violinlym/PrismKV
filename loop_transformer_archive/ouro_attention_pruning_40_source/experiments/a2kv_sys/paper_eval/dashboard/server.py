"""Live Experiment Observatory Web Server (SQLite + 10-Min Auto-Sync + Real-Time 8xA100 Telemetry).

Serves the self-contained research dashboard on `0.0.0.0:8765` with zero external CDN dependencies:
  - GET  /                : Interactive Live Observatory UI
  - GET  /api/overview    : Complete SQLite snapshot (models, eval_runs, serving_metrics, sync_log)
  - GET  /api/gpus        : Real-time 8x A100 nvidia-smi + running job telemetry
  - POST /api/refresh     : On-demand immediate incremental DB sync
  - GET  /api/export/csv  : Download all eval_runs as CSV
  - GET  /api/export/json : Download complete database snapshot as JSON
"""
import argparse
import csv
import io
import json
import sqlite3
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DASH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DASH_DIR))

from sync_db import DATASET_META, DB_PATH, METHODS_SPEC, build_novelty_payload, query_active_jobs, query_gpus, sync_db

SYNC_INTERVAL_SEC = 600  # 10 minutes exact auto-sync
_SYNC_LOCK = threading.Lock()
_LAST_SYNC_MONO = 0.0
_LAST_SYNC_INFO: dict = {}


def do_sync(force: bool = False) -> dict:
    global _LAST_SYNC_MONO, _LAST_SYNC_INFO
    with _SYNC_LOCK:
        info = sync_db(force_rescore=force)
        _LAST_SYNC_MONO = time.monotonic()
        _LAST_SYNC_INFO = info
        return info


def _auto_sync_loop():
    while True:
        time.sleep(SYNC_INTERVAL_SEC)
        try:
            info = do_sync(force=False)
            print(f"[auto-sync 10m] {info['ts']} done={info['done_items']}/{info['total_items']} ({info['elapsed_s']}s)", flush=True)
        except Exception as e:
            print(f"[auto-sync error] {e}", flush=True)


def load_overview_payload() -> dict:
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    models = [dict(r) for r in conn.execute("SELECT * FROM models")]
    for m in models:
        m['datasets'] = json.loads(m.pop('datasets_json', '[]'))
    runs = [dict(r) for r in conn.execute(
        "SELECT model_id, dataset, method, label, tier, target_comp_pct, is_ours, sort_order, "
        "done, total, pct, score, delta_vs_full, avg_pre_pld, avg_end_pld, comp_pct, avg_live_pct, status, updated_at "
        "FROM eval_runs ORDER BY model_id, dataset, sort_order"
    )]
    serving = [dict(r) for r in conn.execute(
        "SELECT * FROM serving_metrics ORDER BY source, context_len, b_max"
    )]
    history = [dict(r) for r in conn.execute(
        "SELECT * FROM sync_log ORDER BY id DESC LIMIT 144"
    )][::-1]
    conn.close()

    elapsed_since = max(0.0, time.monotonic() - _LAST_SYNC_MONO) if _LAST_SYNC_MONO > 0 else 0.0
    next_in = max(0, int(SYNC_INTERVAL_SEC - elapsed_since))
    return dict(
        last_sync=_LAST_SYNC_INFO,
        sync_interval_sec=SYNC_INTERVAL_SEC,
        next_sync_in_sec=next_in,
        dataset_meta=DATASET_META,
        methods_meta=[
            dict(method=m[0], label=m[1], tier=m[2], target_comp_pct=m[3], is_ours=m[4], sort_order=m[5])
            for m in METHODS_SPEC
        ],
        models=models,
        eval_runs=runs,
        serving_metrics=serving,
        history=history,
        novelty=build_novelty_payload(),
    )


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # Keep server log clean

    def _send_bytes(self, body: bytes, content_type: str, code: int = 200, extra_headers: dict | None = None):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-cache')
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in ('/', '/index.html'):
            html = (DASH_DIR / 'index.html').read_bytes()
            self._send_bytes(html, 'text/html; charset=utf-8')
        elif path == '/api/overview':
            payload = load_overview_payload()
            self._send_bytes(json.dumps(payload, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
        elif path == '/api/gpus':
            data = dict(gpus=query_gpus(), active_jobs=query_active_jobs())
            self._send_bytes(json.dumps(data, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
        elif path == '/api/export/json':
            payload = load_overview_payload()
            self._send_bytes(
                json.dumps(payload, indent=2, ensure_ascii=False).encode('utf-8'),
                'application/json; charset=utf-8',
                extra_headers={'Content-Disposition': 'attachment; filename="a2kv_eval_tracker.json"'},
            )
        elif path == '/api/export/csv':
            payload = load_overview_payload()
            buf = io.StringIO()
            rows = payload['eval_runs']
            if rows:
                w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            self._send_bytes(
                buf.getvalue().encode('utf-8'),
                'text/csv; charset=utf-8',
                extra_headers={'Content-Disposition': 'attachment; filename="a2kv_eval_runs.csv"'},
            )
        else:
            self._send_bytes(b'Not Found', 'text/plain', 404)

    def do_POST(self):
        path = self.path.split('?')[0]
        if path == '/api/refresh':
            info = do_sync(force=False)
            self._send_bytes(json.dumps(info, ensure_ascii=False).encode('utf-8'), 'application/json; charset=utf-8')
        else:
            self._send_bytes(b'Not Found', 'text/plain', 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', type=str, default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8765)
    args = ap.parse_args()

    print(f'[dashboard] Initial SQLite sync -> {DB_PATH}', flush=True)
    info = do_sync(force=False)
    print(f'[dashboard] Ready: {info}', flush=True)

    t = threading.Thread(target=_auto_sync_loop, daemon=True)
    t.start()

    srv = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f'[dashboard] Serving Live Observatory at http://{args.host}:{args.port} (auto-sync every 10 min)', flush=True)
    srv.serve_forever()


if __name__ == '__main__':
    main()
