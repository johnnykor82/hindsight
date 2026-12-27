"""Provider-neutral rerank batching in ``CrossEncoderModel.predict()``.

When ``rerank_batch_size`` > 0 the base class splits the (query, document) pairs into
chunks of that size and dispatches the chunks as parallel backend calls, so a large
candidate pool does not become one giant request. The value is set by
``create_cross_encoder`` from the generic ``HINDSIGHT_API_RERANKER_BATCH_SIZE`` config
and lives on the base class, so every provider that implements ``_predict`` honors it.
``0`` (the default) keeps the historical single-call behavior.

The optional cap ``rerank_max_concurrent`` (generic ``HINDSIGHT_API_RERANKER_MAX_CONCURRENT``)
bounds how many chunk requests may be in flight process-wide, across all recalls and encoder
instances. That cap semaphore is module-level shared state, so the
``_reset_shared_chunk_semaphore`` fixture below resets it around every test — the cap tests
must control its lifetime, or one test's leftover semaphore state could shape another's.
"""

import asyncio

import pytest
from aiohttp import web

from hindsight_api.config import HindsightConfig, clear_config_cache
from hindsight_api.engine import cross_encoder
from hindsight_api.engine.aiohttp_session import UpstreamHTTPError
from hindsight_api.engine.cross_encoder import LiteLLMCrossEncoder, create_cross_encoder_from_env
from hindsight_api.engine.remote_retry import RetryPolicy
from tests.aiohttp_stub import stub_server


@pytest.fixture(autouse=True)
def _reset_shared_chunk_semaphore():
    """Reset the process-wide chunk-cap semaphore so cap tests are order-independent."""
    cross_encoder._chunk_dispatch_semaphore = None
    cross_encoder._chunk_dispatch_capacity = 0
    yield
    cross_encoder._chunk_dispatch_semaphore = None
    cross_encoder._chunk_dispatch_capacity = 0


def _score(doc: str) -> float:
    """Deterministic, unique-per-document score so a mapping error is visible."""
    return (sum(ord(c) for c in doc) % 100000) / 100000.0


def _cohere(docs: list[str]) -> dict:
    """Cohere-shaped body: results sorted best-first, ``index`` = input position."""
    results = [{"index": i, "relevance_score": _score(d), "document": {"text": d}} for i, d in enumerate(docs)]
    results.sort(key=lambda r: -r["relevance_score"])
    return {"results": results}


def _encoder(base_url: str, batch_size: int, max_concurrent: int = 0) -> LiteLLMCrossEncoder:
    # rerank_batch_size / rerank_max_concurrent are normally set by create_cross_encoder;
    # set them directly here to unit-test the base-class chunking. traces_calls off
    # isolates chunking from tracing.
    enc = LiteLLMCrossEncoder(api_base=base_url, model="m")
    enc.rerank_batch_size = batch_size
    enc.rerank_max_concurrent = max_concurrent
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


@pytest.mark.asyncio
async def test_cap_bounds_inflight_chunks_within_one_recall():
    # SC-003: bs=25, cap=2, 100 pairs -> all 4 chunks complete, at most 2 in flight at once.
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
        scores = await _predict(_encoder(base_url, 25, max_concurrent=2), [("запрос", d) for d in docs])

    assert len(requests) == 4, f"expected 4 chunks, got {len(requests)}"
    assert all(len(r["documents"]) == 25 for r in requests)
    assert inflight["max"] <= 2, f"cap violated: {inflight['max']} chunks in flight"
    assert all(abs(scores[i] - _score(docs[i])) < 1e-9 for i in range(100))


@pytest.mark.asyncio
async def test_cap_is_shared_across_concurrent_recalls():
    # SC-004: two concurrent recalls (two encoder instances) x 4 chunks each, cap=4 ->
    # at most 4 chunk requests in flight across BOTH recalls combined: the cap is
    # process-wide, not per predict() call.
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
        encoder_a = _encoder(base_url, 25, max_concurrent=4)
        encoder_b = _encoder(base_url, 25, max_concurrent=4)
        await asyncio.gather(
            _predict(encoder_a, [("q1", d) for d in docs]),
            _predict(encoder_b, [("q2", d) for d in docs]),
        )

    assert len(requests) == 8, f"expected 4 chunks per recall, got {len(requests)}"
    assert inflight["max"] <= 4, f"process-wide cap violated: {inflight['max']} in flight"


@pytest.mark.asyncio
async def test_cap_off_keeps_head_concurrent_dispatch():
    # SC-008: cap unset (0) with chunking enabled -> HEAD behavior: chunks dispatch
    # concurrently with no cap queueing (with a delaying stub, they overlap in flight).
    inflight = {"n": 0, "max": 0}

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        inflight["n"] += 1
        inflight["max"] = max(inflight["max"], inflight["n"])
        try:
            await asyncio.sleep(0.05)  # widen the overlap window
            return web.json_response(_cohere(body.get("documents", [])))
        finally:
            inflight["n"] -= 1

    docs = [f"документ {i} " + "слово " * (i + 1) for i in range(100)]
    async with stub_server(handler) as base_url:
        await _predict(_encoder(base_url, 25), [("запрос", d) for d in docs])

    assert inflight["max"] >= 2, f"chunks did not overlap (max inflight={inflight['max']})"


def test_factory_wires_batch_size_and_max_concurrent(monkeypatch):
    # SC-006 / REQ-004: create_cross_encoder_from_env() sets both generic attributes.
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_PROVIDER", "litellm")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_BATCH_SIZE", "25")
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", "4")
    clear_config_cache()
    try:
        encoder = create_cross_encoder_from_env()
        assert isinstance(encoder, LiteLLMCrossEncoder)
        assert encoder.rerank_batch_size == 25
        assert encoder.rerank_max_concurrent == 4
    finally:
        clear_config_cache()


@pytest.mark.asyncio
async def test_empty_pair_list_returns_empty_without_backend_call():
    # SC-007: empty input -> [] with zero backend calls (base-class guard).
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response(_cohere(body.get("documents", [])))

    async with stub_server(handler) as base_url:
        scores = await _predict(_encoder(base_url, 25), [])

    assert scores == []
    assert requests == []


@pytest.mark.asyncio
async def test_pool_equal_to_batch_size_is_a_single_call():
    # SC-007 boundary: pool size == batch size -> the len(pairs) <= bs branch, one call.
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response(_cohere(body.get("documents", [])))

    async with stub_server(handler) as base_url:
        await _predict(_encoder(base_url, 25), [("q", f"d{i}") for i in range(25)])

    assert len(requests) == 1
    assert len(requests[0]["documents"]) == 25


@pytest.mark.asyncio
async def test_chunk_failure_propagates_after_retry_budget():
    # SC-007: every chunk fails; after the chunk's own retry budget is exhausted the
    # error propagates out of predict() — no partial scores, no silent drop.
    requests: list[dict] = []

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        requests.append(body)
        return web.json_response({"error": "boom"}, status=500)

    async with stub_server(handler) as base_url:
        enc = _encoder(base_url, 25)
        # Fast-backoff policy: max_retries=1 -> 2 attempts per chunk, then raise.
        enc.retry_policy = RetryPolicy(max_retries=1, initial_backoff=0.01, max_backoff=0.02, budget_seconds=5.0)
        with pytest.raises(UpstreamHTTPError):
            await _predict(enc, [("q", f"d{i}") for i in range(100)])

    # All 4 chunks reached the backend at least once, and the failing chunk retried
    # (max_retries=1 -> its second attempt is visible too). The exact total is racy:
    # gather propagates the first chunk's error while the other chunks' retries are
    # still in flight — the criterion is the propagation, not a retry census.
    assert len(requests) >= 4


def test_config_reads_rerank_max_concurrent(monkeypatch):
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", "4")
    assert HindsightConfig.from_env().reranker_max_concurrent == 4


def test_config_rerank_max_concurrent_defaults_to_zero(monkeypatch):
    monkeypatch.delenv("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", raising=False)
    assert HindsightConfig.from_env().reranker_max_concurrent == 0


def test_config_rerank_max_concurrent_zero_is_accepted(monkeypatch):
    # SC-005: explicit 0 is valid and means cap off.
    monkeypatch.setenv("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", "0")
    assert HindsightConfig.from_env().reranker_max_concurrent == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("HINDSIGHT_API_RERANKER_BATCH_SIZE", "abc"),
        ("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", "abc"),
        ("HINDSIGHT_API_RERANKER_MAX_CONCURRENT", "-1"),
    ],
)
def test_config_rejects_invalid_rerank_settings(monkeypatch, key, value):
    # SC-005: non-integer for either key, and a negative cap -> ValueError at startup.
    monkeypatch.setenv(key, value)
    with pytest.raises(ValueError):
        HindsightConfig.from_env()
