"""Provider-neutral rerank batching in ``CrossEncoderModel.predict()``.

When ``rerank_batch_size`` > 0 the base class splits the (query, document) pairs into
chunks of that size and dispatches the chunks as parallel backend calls, so a large
candidate pool does not become one giant request. The value is set by
``create_cross_encoder`` from the generic ``HINDSIGHT_API_RERANKER_BATCH_SIZE`` config
and lives on the base class, so every provider that implements ``_predict`` honors it.
``0`` (the default) keeps the historical single-call behavior.
"""

import asyncio

import pytest
from aiohttp import web

from hindsight_api.config import HindsightConfig
from hindsight_api.engine.cross_encoder import LiteLLMCrossEncoder
from tests.aiohttp_stub import stub_server


def _score(doc: str) -> float:
    """Deterministic, unique-per-document score so a mapping error is visible."""
    return (sum(ord(c) for c in doc) % 100000) / 100000.0


def _cohere(docs: list[str]) -> dict:
    """Cohere-shaped body: results sorted best-first, ``index`` = input position."""
    results = [{"index": i, "relevance_score": _score(d), "document": {"text": d}} for i, d in enumerate(docs)]
    results.sort(key=lambda r: -r["relevance_score"])
    return {"results": results}


def _encoder(base_url: str, batch_size: int) -> LiteLLMCrossEncoder:
    # rerank_batch_size is normally set by create_cross_encoder; set it directly here to
    # unit-test the base-class chunking. traces_calls off isolates chunking from tracing.
    enc = LiteLLMCrossEncoder(api_base=base_url, model="m")
    enc.rerank_batch_size = batch_size
    enc.traces_calls = False
    return enc


async def _predict(enc: LiteLLMCrossEncoder, pairs):
    await enc.initialize()
    return await enc.predict(pairs)


@pytest.mark.asyncio
async def test_batch_size_splits_into_parallel_chunks_and_maps_scores():
    requests: list[dict] = []
    inflight = {"n": 0, "max": 0}

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        inflight["n"] += 1
        inflight["max"] = max(inflight["max"], inflight["n"])
        try:
            await asyncio.sleep(0.05)  # widen the overlap window
            return web.json_response(_cohere(body.get("documents", [])))
        finally:
            inflight["n"] -= 1

    docs = [f"документ {i} " + "слово " * (i + 1) for i in range(100)]
    async with stub_server(handler) as base_url:
        scores = await _predict(_encoder(base_url, 25), [("запрос", d) for d in docs])

    assert len(requests) == 4, f"expected 4 chunks, got {len(requests)}"
    assert all(len(r["documents"]) == 25 for r in requests)
    # Every document's score landed at its own global position (mapping is exact).
    assert all(abs(scores[i] - _score(docs[i])) < 1e-9 for i in range(100))
    # Parallel, not sequential: chunks overlapped in flight.
    assert inflight["max"] >= 2, f"chunks did not overlap (max inflight={inflight['max']})"


@pytest.mark.asyncio
async def test_batch_size_zero_keeps_a_single_call():
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response(_cohere(body.get("documents", [])))

    async with stub_server(handler) as base_url:
        # Default rerank_batch_size (0) — historical behavior, one call for all pairs.
        await _predict(_encoder(base_url, 0), [("q", f"d{i}") for i in range(100)])

    assert len(requests) == 1
    assert len(requests[0]["documents"]) == 100


@pytest.mark.asyncio
async def test_batch_size_larger_than_the_pool_is_a_single_call():
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response(_cohere(body.get("documents", [])))

    async with stub_server(handler) as base_url:
        await _predict(_encoder(base_url, 150), [("q", f"d{i}") for i in range(10)])

    assert len(requests) == 1
    assert len(requests[0]["documents"]) == 10


@pytest.mark.asyncio
async def test_each_query_group_is_chunked_and_mapped_independently():
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response(_cohere(body.get("documents", [])))

    docs1 = [f"первый {i} " + "рыба " * (i + 1) for i in range(50)]
    docs2 = [f"второй {i} " + "масло " * (i + 1) for i in range(50)]
    async with stub_server(handler) as base_url:
        scores = await _predict(_encoder(base_url, 25), [("q1", d) for d in docs1] + [("q2", d) for d in docs2])

    assert len(requests) == 4
    assert sum(1 for r in requests if r["query"] == "q1") == 2
    assert sum(1 for r in requests if r["query"] == "q2") == 2
    alldocs = docs1 + docs2
    assert all(abs(scores[i] - _score(alldocs[i])) < 1e-9 for i in range(100))


def test_config_reads_rerank_batch_size(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_BATCH_SIZE", "25")
    assert HindsightConfig.from_env().reranker_batch_size == 25


def test_config_rerank_batch_size_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("HINDSIGHT_API_RERANKER_BATCH_SIZE", raising=False)
    assert HindsightConfig.from_env().reranker_batch_size == 0