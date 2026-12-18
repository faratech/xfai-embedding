"""Phase 2 (backfill_es_from_mysql) must L2-normalize post vectors too (#1461, #822).

MySQL stores the raw text-embedding-3-small vector (norm ~1.0004); the live
wf_wf content_vector is dot_product, which rejects non-unit vectors. Offline:
scan, streaming_bulk and the DB cursor are all stubbed.
"""
import asyncio
import math
import struct
from contextlib import asynccontextmanager
from unittest import mock

import tiktoken

# The module builds a cl100k_base tokenizer at import, which downloads the BPE
# file when it is not cached. Phase 2 never tokenizes, so stub it for import.
with mock.patch.object(tiktoken, "get_encoding", lambda name: object()):
    import generate_all_embeddings as gae


def _raw_vector():
    vec = [0.0] * gae.EMBEDDING_DIM
    vec[0] = 1.0004
    return struct.pack(f"{gae.EMBEDDING_DIM}f", *vec)


def _run_backfill(monkeypatch, ids, bulk_result):
    captured = []

    def fake_scan(es, **kwargs):
        for doc_id in ids:
            yield {"_id": doc_id}

    def fake_streaming_bulk(es, actions, raise_on_error=True):
        assert raise_on_error is False
        for action in actions:
            captured.append(action)
            yield bulk_result(action)

    class FakeCursor:
        def __init__(self):
            self.rows = []

        async def execute(self, sql, params):
            if "post_id IN" in sql:
                self.rows = [{"post_id": p, "embedding": _raw_vector()} for p in params]
            else:
                self.rows = [{"thread_id": t, "embedding": _raw_vector()} for t in params]

        async def fetchall(self):
            return self.rows

    @asynccontextmanager
    async def fake_cursor(dict_cursor=False):
        yield FakeCursor()

    monkeypatch.setattr(gae, "scan", fake_scan)
    monkeypatch.setattr(gae, "streaming_bulk", fake_streaming_bulk)
    monkeypatch.setattr(gae, "get_async_db_cursor", fake_cursor)

    gen = object.__new__(gae.CombinedEmbeddingGenerator)
    gen.es = object()
    gen.shutdown = False
    gen.progress = gae.Progress()
    filled = asyncio.run(gen.backfill_es_from_mysql())
    return filled, captured


def test_post_backfill_writes_unit_length_vectors(monkeypatch):
    filled, actions = _run_backfill(
        monkeypatch, ["post-7", "thread-9"], lambda a: (True, {"update": {"_id": a["_id"]}}))
    assert filled == 2
    by_id = {a["_id"]: a["doc"]["content_vector"] for a in actions}
    for doc_id in ("post-7", "thread-9"):
        norm = math.sqrt(sum(x * x for x in by_id[doc_id]))
        assert abs(norm - 1.0) < 1e-6, (doc_id, norm)


def test_post_backfill_reports_es_rejections(monkeypatch, capsys):
    rejected = (False, {"update": {"_id": "post-7", "error": {"type": "document_parsing_exception"}}})
    filled, _ = _run_backfill(monkeypatch, ["post-7"], lambda a: rejected)
    assert filled == 0
    out = capsys.readouterr().out
    assert "1 of 1 docs rejected by ES" in out
