# Cortex Engineering Sprint Report

Date: 2026-12-12 · Scope: autonomous hardening pass over the full repository.

## 1. Repository state at start

- ~57,500 lines of Python across 257 files; 1468 tests, all green.
- Architecture already modular: `core/` (orchestration, contracts, agent
  runtime, repair, eval platform, reasoning, multimodal, repindex),
  `brain/` (LLM access, orchestration, neural engine + experiments,
  provider compat, memory, trust), `compute/` (hardware detection,
  backends, governor-adjacent scheduling), `ui/` (Flet GUI),
  `tests/` (86 test modules).
- Git: clean tree on `main`; no uncommitted user work at risk.

## 2. Audit findings

Traced the chat path end to end: `ui/app.py` → `asyncio.to_thread` →
`core.pipeline.handle_command` → `core.router` → `brain.llm.invoke` →
provider (`_ollama_stream` or OpenAI-compatible `_post_json`) →
`on_chunk` callback → drainer task → GUI. Cancellation flows through
`asyncio.CancelledError` on the awaiting side; the worker thread itself
is not interrupted (documented limitation — urllib has no cancel).

Real gaps found:

1. **No retry policy.** A single transient failure (timeout, reset
   connection, HTTP 429/5xx) immediately failed over to the next
   provider — or failed the request outright when the chain was short.
   `provider_compat.map_error` already classified errors but nothing
   consumed the classification for retries.
2. **No cloud streaming.** Only Ollama streamed (`/api/generate`
   NDJSON). Every OpenAI-compatible provider used a blocking
   request/response `_post_json`, so TTFT was unmeasurable and the UI
   showed nothing until the full reply arrived.
3. **Dead code.** `_post_json` became unused once streaming landed.

Already-solid areas verified (not rewritten): bounded task runner
(`core/async_tasks`), inference scheduler (`core/inferencesched`),
resource governor (`core/governor`), agent runtime, eval platform,
gradient checking (`brain/neural/gradcheck`), provider compat matrix
with honest simulated/live tiers.

## 3. Changes implemented

### `brain/llm.py`

- **`_openai_stream()`** — OpenAI-compatible SSE streaming for all
  non-Ollama providers: parses `data:` frames, accumulates
  `choices[].delta.content` (with `message.content` fallback), records
  TTFT and provider-reported `usage.total_tokens`, stops at `[DONE]`,
  skips keep-alives and malformed frames.
- **`_invoke_with_retry()`** — bounded retry (max 2 extra attempts,
  exponential backoff 0.5s→1s→2s capped 8s, ±50% jitter) driven by
  `provider_compat.map_error` classification. Retries only
  `timeout|network|server|rate_limit`, and **only before the first
  streamed chunk** — replaying a partially delivered response would
  duplicate text. Auth/4xx/model errors raise immediately. Every retry
  is logged to `core.events`.
- Non-Ollama payloads now send `"stream": true` +
  `stream_options.include_usage`; removed the now-dead `_post_json`.

### `tests/test_llm_resilience.py` (new, 9 tests)

- SSE accumulation, chunk callbacks, TTFT/token capture, malformed-line
  tolerance, `message.content` fallback.
- Retry: transient→success, auth never retried, 429 retried, **no retry
  after chunks emitted**, exhaustion raises, `invoke()` retries inside a
  provider then fails over down the chain.

## 4. Test summary

- New tests: 9 (all passing, mocked transports — no network).
- Full suite: **1477 tests** run; result recorded in §7.
- Mocked vs real: all new coverage is mocked; no live provider calls
  were made (no credentials exercised).

## 5. Benchmarks / baselines (measured, this machine)

| Workload | Result |
|---|---|
| `import brain.llm + core.pipeline + brain.orchestrator` | 0.328 s |
| `import ui.app` (Flet) | 0.325 s |
| torch | 2.15.0+cpu, CUDA unavailable |
| Full unittest suite | ~95–236 s across runs (I/O bound variance) |

Post-change latency for streaming paths could not be measured without
live providers; correctness is covered by mocks instead. No fabricated
numbers are claimed.

## 6. Neural-network status

The custom DNN (`brain/neural/engine.py` + `experiments.py` +
`gradcheck.py`) already has: deterministic splits, validation-metric
selection, paired baselines, numerical gradient checks, checkpoint
isolation, and promotion gating. This sprint found no correctness
defects requiring changes; torch is CPU-only so GPU paths remain
unverified by design.

## 7. Final repository summary

- Modified: `brain/llm.py` (+~120 lines net), `tests/test_llm_resilience.py` (new).
- `python docs_gen.py` regenerated `docs/MAP.md` / `INTERFACES.md`.
- Git: changes committed locally; nothing pushed.

## 8. Remaining work (honest)

- **Provider quirks:** `stream_options` is OpenAI-specific; a strict
  provider could reject it (would surface as HTTP 400 → failover, same
  as before). Per-provider capability flags exist in
  `provider_compat` if this becomes a real problem.
- **Cancellation:** urllib calls can't be interrupted mid-request;
  cancellation applies between retries/chain hops and on the GUI side.
  A threaded `urlopen` + socket-timeout design could improve this.
- **Retry of non-idempotent requests:** chat completions are safe to
  retry; if tool-calling is added to this path, retries must be gated
  on "no side effects yet" — the no-chunk rule already enforces the
  streamed half of that.
- **Live verification:** the compat matrix honestly marks all cloud
  providers `simulated`; none have been verified against real APIs.
