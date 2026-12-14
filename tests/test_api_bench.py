"""[M5-01 web console] Measurements: frozen workload requests on n endpoints at once, and the 1→2→3 chain."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.bench import BenchService, load_requests, speedups, summarize
from tests.api_fakes import HEADERS, FakeStore, build, endpoint


def sse(text_tokens: int) -> bytes:
    chunks = [{"choices": [{"delta": {"content": "x"}, "finish_reason": None}]} for _ in range(text_tokens)]
    chunks.append({"choices": [{"delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": text_tokens}})
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"


class Registry:
    def __init__(self, rows: list[dict], baseline: str | None = None) -> None:
        self.rows = {r["endpoint_id"]: r for r in rows}
        self._baseline = baseline

    def get(self, endpoint_id, *, with_key=False):
        return {**self.rows[endpoint_id], "api_key": "k" if with_key else None}

    def baseline(self):
        return self.rows.get(self._baseline)

    def caller(self, endpoint_id):
        return endpoint_id


def test_frozen_workload_requests_cycle_and_drop_the_model_field():
    w1 = load_requests("W1", 32)
    assert len(w1) == 32 and w1[30] == w1[0] and "model" not in w1[0]
    assert w1[0]["max_tokens"] == 3072 and w1[0]["response_format"] == {"type": "json_object"}
    assert len(load_requests("W2", 5)) == 5 and load_requests("W3", 1)[0]["max_tokens"] == 768
    with pytest.raises(ValueError):
        load_requests("W9", 1)


def test_summary_and_speedup_follow_the_campaign_definition():
    samples = [{"ok": True, "ttft_ms": 50, "tpot_ms": 20, "latency_ms": 1000, "completion_tokens": 50},
               {"ok": True, "ttft_ms": 70, "tpot_ms": 24, "latency_ms": 1300, "completion_tokens": 50},
               {"ok": False, "error": "HTTP 500"}]
    cell = summarize(samples, wall_ms=2000)
    assert cell == {"n": 3, "n_ok": 2, "ttft_ms_p50": 60.0, "tpot_ms_p50": 22.0, "latency_ms_p50": 1150.0,
                    "throughput_tps": 50.0, "errors": ["HTTP 500"]}
    cells = [{"endpoint_id": "ep_base", "load": 1, "tpot_ms_p50": 20.0}, {"endpoint_id": "ep_fast", "load": 1, "tpot_ms_p50": 14.0},
             {"endpoint_id": "ep_fast", "load": 8, "tpot_ms_p50": 30.0}]
    speedups(cells, "ep_base")
    assert [c["speedup_vs_baseline"] for c in cells] == [1.0, pytest.approx(20 / 14), None]


def service(store, registry, **kwargs):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":  # the wake-up check before measuring
            return httpx.Response(200, json={"data": [{"id": "model"}]})
        body = json.loads(request.content)
        assert body["stream"] is True and body["model"].startswith("model-")
        return httpx.Response(200, content=sse(5), headers={"content-type": "text/event-stream"})

    kwargs.setdefault("spawn", lambda target, args: target(*args))
    return BenchService(store, registry, async_client=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                        new_id=lambda: "bn_000000000001", **kwargs)


def test_speed_run_measures_every_endpoint_at_every_load():
    store = FakeStore()
    rows = [endpoint("ep_base", "vanilla"), endpoint("ep_fast", "flexsds-serve")]
    for row in rows:
        row["model_id"] = f"model-{row['endpoint_id']}"
    bench = service(store, Registry(rows, baseline="ep_base"))
    run_id = bench.start({"kind": "speed", "endpoint_ids": ["ep_base", "ep_fast"], "workload": "W2", "loads": [1, 2],
                          "requests": 3, "repeats": 1})
    run = bench.get(run_id)
    assert run["status"] == "done" and run["progress"] == {"done": 12, "total": 12}
    cells = run["result"]["cells"]
    assert [(c["endpoint_id"], c["load"], c["n_ok"]) for c in cells] == [
        ("ep_base", 1, 3), ("ep_fast", 1, 3), ("ep_base", 2, 3), ("ep_fast", 2, 3)]
    assert run["result"]["baseline"] == "ep_base" and run["result"]["live"] is True
    assert all(c["speedup_vs_baseline"] is not None for c in cells)


def test_a_load_gets_at_least_as_many_requests_as_simultaneous_users():
    # 8 requests can never put 32 users on an endpoint at once, so the level gets 32
    row = {**endpoint("ep_a", "vanilla"), "model_id": "model-a"}
    bench = service(FakeStore(), Registry([row]))
    run = bench.get(bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W2", "loads": [1, 8, 32],
                                 "requests": 8, "repeats": 1}))
    assert [(c["load"], c["n"], c["n_ok"]) for c in run["result"]["cells"]] == [(1, 8, 8), (8, 8, 8), (32, 32, 32)]
    assert run["progress"] == {"done": 48, "total": 48}


def test_warm_up_requests_are_sent_once_per_endpoint_before_the_first_load_and_are_not_measured():
    posts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        posts.append(request.url.host)
        return httpx.Response(200, content=sse(5), headers={"content-type": "text/event-stream"})

    rows = [{**endpoint(eid, eid), "model_id": "model-x", "base_url": f"https://{eid.replace('_', '-')}.test/v1"}
            for eid in ("ep_a", "ep_b")]
    bench = BenchService(FakeStore(), Registry(rows), spawn=lambda target, args: target(*args),
                         async_client=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                         new_id=lambda: "bn_000000000001")
    run = bench.get(bench.start({"kind": "speed", "endpoint_ids": ["ep_a", "ep_b"], "workload": "W2", "loads": [1, 2],
                                 "requests": 2, "repeats": 1, "warmup": 3}))
    assert run["status"] == "done", run["error"]
    assert sorted(posts[:6]) == ["ep-a.test"] * 3 + ["ep-b.test"] * 3 and len(posts) == 6 + 8
    assert run["progress"] == {"done": 8, "total": 8} and run["result"]["warmup"] == 3
    assert [c["n"] for c in run["result"]["cells"]] == [2, 2, 2, 2]


def _observed_run(store, observe):
    """Run 2 warm-up requests, then 3 requests for 1 user and 3 for 2 users; ``observe(bench)`` is called while the
    endpoint answers each of them, as the page does when it asks for the progress."""
    seen: list = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": []})
        seen.append(observe(bench))
        return httpx.Response(200, content=sse(5), headers={"content-type": "text/event-stream"})

    bench = BenchService(store, Registry([{**endpoint("ep_a", "a"), "model_id": "model-a"}]),
                         spawn=lambda target, args: target(*args), new_id=lambda: "bn_000000000001",
                         async_client=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    run = bench.get(bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W2", "loads": [1, 2],
                                 "requests": 3, "repeats": 1, "warmup": 2}))
    assert run["status"] == "done", run["error"]
    return seen, run


def test_progress_counts_each_finished_request_once_the_warm_up_is_over():
    # a level takes minutes: counting only finished levels leaves the page on "Đang khởi tạo…" while it measures
    seen, run = _observed_run(FakeStore(), lambda bench: bench.get("bn_000000000001")["progress"])
    assert seen[:2] == [{"done": 0, "total": 0}] * 2  # warm-up
    assert seen[2:5] == [{"done": 0, "total": 6}, {"done": 1, "total": 6}, {"done": 2, "total": 6}]  # one user
    assert [p["done"] for p in seen[5:]] == sorted(p["done"] for p in seen[5:]) and seen[5]["done"] == 3  # two users
    assert run["progress"] == {"done": 6, "total": 6}


def test_history_tells_the_same_progress_as_the_run_and_leaves_old_runs_alone():
    store = FakeStore()
    store.create_bench("bn_00000000000a", "speed", {"loads": [1]})
    store.update_bench("bn_00000000000a", "done", progress={"done": 32, "total": 32})
    seen, _ = _observed_run(store, lambda bench: {r["run_id"]: r["progress"] for r in bench.list()})
    assert [rows["bn_000000000001"] for rows in seen[2:5]] == [{"done": n, "total": 6} for n in (0, 1, 2)]
    assert all(rows["bn_00000000000a"] == {"done": 32, "total": 32} for rows in seen)


def test_counting_requests_does_not_write_to_the_database():
    # a write blocks the loop that is timing the other requests, so it stays between the levels
    store, written = FakeStore(), []
    update = store.update_bench

    def record(run_id, status, **fields):
        written.append((status, fields.get("progress")))
        update(run_id, status, **fields)

    store.update_bench = record
    _observed_run(store, lambda bench: None)
    assert written == [("running", {"done": 0, "total": 0}), ("running", {"done": 3, "total": 6}),
                       ("running", {"done": 6, "total": 6}), ("done", {"done": 6, "total": 6})]


def test_route_passes_the_warm_up_count_and_bounds_it():
    class Recorder:
        def __init__(self) -> None:
            self.configs: list[dict] = []

        def start(self, config):
            self.configs.append(config)
            return "bn_000000000001"

    recorder = Recorder()
    app, store, _ = build(bench=recorder)
    ids = [store.list_endpoints()[0]["endpoint_id"]]
    body = {"kind": "speed", "endpoint_ids": ids, "workload": "W1", "loads": [1, 8, 32], "requests": 8}
    with TestClient(app) as client:
        assert client.post("/api/bench", headers=HEADERS, json={**body, "warmup": 3}).status_code == 202
        assert client.post("/api/bench", headers=HEADERS, json=body).status_code == 202
        assert client.post("/api/bench", headers=HEADERS, json={**body, "warmup": 4}).status_code == 422
        assert client.post("/api/bench", headers=HEADERS, json={**body, "loads": [64]}).status_code == 422
    assert [c["warmup"] for c in recorder.configs] == [3, 0]


def test_only_one_measurement_at_a_time():
    store = FakeStore()
    bench = service(store, Registry([endpoint("ep_a", "a")]), spawn=lambda target, args: None)
    bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W1", "loads": [1], "requests": 1, "repeats": 1})
    with pytest.raises(RuntimeError, match="Đang có một lần đo"):
        bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W1", "loads": [1], "requests": 1,
                     "repeats": 1})


class ChainPipeline:
    def read_text(self, data, result):
        assert data.startswith(b"\xff\xd8")
        result["timings_ms"]["ocr"] = 900.0
        return "MINIMART ANAN"

    def run_endpoint(self, job_id, storage_path, text, ep):
        from types import SimpleNamespace

        payload = {"seller": {"name": "MINIMART ANAN"},
                   "totals": {"total_amount": {"value": 42000 if ep["endpoint_id"] != "ep_bad" else 1}}}
        success = SimpleNamespace(canonical_payload=payload, latency_ms=1000.0)
        return {"success": success, "report": {"endpoint_id": ep["endpoint_id"], "name": ep["name"], "valid": True,
                                                 "latency_ms": 1000.0, "tpot_ms": 20.0}}


class ChainReports:
    def run(self, caller):
        return {"questions": [{"question_id": "Q1", "status": "ok", "rows": [[42000]]}],
                "report": {"status": "ok", "text": "Tổng 42.000 đ" if caller != "ep_bad" else "Khác"},
                "number_check": {"numbers": 1, "ungrounded": []}, "timings_ms": {"node2": 6000.0, "node3": 4000.0}}


def test_chain_runs_node1_then_q1_q6_then_the_report_on_each_endpoint():
    store = FakeStore()
    rows = [endpoint("ep_base", "vanilla"), endpoint("ep_bad", "khac")]
    bench = service(store, Registry(rows, baseline="ep_base"), pipeline=ChainPipeline(), reports=ChainReports())
    run_id = bench.start({"kind": "chain", "endpoint_ids": ["ep_base", "ep_bad"], "sample_id": "m0_04_001"})
    run = bench.get(run_id)
    assert run["status"] == "done", run["error"]
    by_id = {r["endpoint_id"]: r for r in run["result"]["endpoints"]}
    assert by_id["ep_base"]["timings_ms"]["node2"] == 6000.0 and by_id["ep_base"]["total_ms"] > 0
    assert by_id["ep_bad"]["same_as_baseline"] == {"node1": False, "node2": True, "node3": False}
    assert by_id["ep_base"]["same_as_baseline"] is None and run["result"]["ocr_ms"] == 900.0


def _waking_bench(store, rows, models_answers, **kwargs):
    """Bench whose endpoints answer /models with the given statuses (one per call) before they are ready."""
    seen: list[str] = []
    answers = list(models_answers)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.method} {request.url.path}")
        if request.method == "GET":
            return httpx.Response(answers.pop(0) if answers else 200, json={"data": [{"id": "m"}]})
        return httpx.Response(200, content=sse(5), headers={"content-type": "text/event-stream"})

    bench = BenchService(store, Registry(rows), async_client=lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                         new_id=lambda: "bn_000000000002", spawn=lambda target, args: target(*args),
                         asleep=lambda s: _noop(), **kwargs)
    return bench, seen


async def _noop():
    return None


def test_speed_run_wakes_sleeping_endpoints_before_measuring():
    """A Modal GPU asleep answers 303/503 for minutes; requests sent then would all fail or time the cold start."""
    store = FakeStore()
    rows = [endpoint("ep_a", "a")]
    rows[0]["model_id"] = "model-a"
    bench, seen = _waking_bench(store, rows, [303, 503])
    run = bench.get(bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W2", "loads": [1],
                                 "requests": 2, "repeats": 1}))
    assert run["status"] == "done"
    assert seen[:3] == ["GET /v1/models"] * 3 and seen[3:] == ["POST /v1/chat/completions"] * 2
    assert run["result"]["cells"][0]["n_ok"] == 2


def test_speed_run_fails_when_an_endpoint_never_wakes():
    store = FakeStore()
    rows = [endpoint("ep_a", "a")]
    rows[0]["model_id"] = "model-a"
    ticks = iter(range(0, 100000, 400))
    bench, seen = _waking_bench(store, rows, [503] * 50, clock=lambda: float(next(ticks)))
    run = bench.get(bench.start({"kind": "speed", "endpoint_ids": ["ep_a"], "workload": "W2", "loads": [1],
                                 "requests": 2, "repeats": 1}))
    assert run["status"] == "failed" and "chưa thức dậy" in run["error"]
    assert "POST /v1/chat/completions" not in seen
