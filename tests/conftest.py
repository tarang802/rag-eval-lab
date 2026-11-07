import os

import pytest

from ragl.store import PostgresStore, SQLiteStore

PG_URL = os.environ.get("RAGL_TEST_DATABASE_URL")


def _params():
    params = ["sqlite"]
    if PG_URL:
        params.append(pytest.param("postgres", marks=pytest.mark.postgres))
    return params


@pytest.fixture(params=_params())
def store(request, tmp_path):
    """Every store test runs on SQLite, and on PostgreSQL when RAGL_TEST_DATABASE_URL is set."""
    if request.param == "sqlite":
        s = SQLiteStore(tmp_path / "ragl.db")
    else:
        s = PostgresStore(PG_URL)
        with s.transaction() as cur:
            cur.execute(
                "TRUNCATE judgments, judge_cache, run_results, runs, chunks, chunk_sets, documents, corpus_versions "
                "RESTART IDENTITY CASCADE"
            )
    yield s
    s.close()

