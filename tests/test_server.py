import json
import threading
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

from helpers import write_corpus
from ragl import pipeline
from ragl.runner import execute, load_config
from ragl.server import make_handler, render_metrics
from ragl.store import SQLiteStore


def test_healthz_and_metrics(tmp_path):
    db = tmp_path / "ragl.db"
    store = SQLiteStore(db)
    pipeline.build(store, write_corpus(tmp_path / "c", {"a.md": "The cat is called Biscuit."}), "v1", "fixed", {"size": 100, "overlap": 0})
    (tmp_path / "gold.yaml").write_text("- {id: cat, question: cat name, doc: a.md, quote: The cat is called Biscuit.}\n", encoding="utf-8")
    execute(store, load_config({"name": "bm25", "corpus": "v1", "chunker": {"name": "fixed", "params": {"size": 100, "overlap": 0}},
                                "retriever": "bm25", "gold": "gold.yaml", "k": 1, "bootstrap_resamples": 100}, base_dir=tmp_path))
    assert 'ragl_run_metric{run="bm25",corpus="v1",metric="recall"} 1.000000' in render_metrics(store)

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(lambda: SQLiteStore(db)))
    port = server.server_address[1]
    threading.Thread(target=lambda: [server.handle_request() for _ in range(2)], daemon=True).start()
    assert json.loads(urlopen(f"http://127.0.0.1:{port}/healthz").read()) == {"status": "ok", "corpus_versions": 1}
    assert "ragl_runs_total 1" in urlopen(f"http://127.0.0.1:{port}/metrics").read().decode()
    server.server_close()
