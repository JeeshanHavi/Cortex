# Test Architecture — Layered Strategy

Suite runs on `python -m unittest discover -s tests` — stdlib only,
no pytest/hypothesis/coverage deps required (helpers provide the
fixture + property-test primitives).

## Layers

| Layer | What | Where | Rules |
|---|---|---|---|
| **unit** | pure functions, single module, temp dirs only | most `test_*.py` | no network, no GPU, no real DataBase |
| **component** | one subsystem + mocked/injected collaborators | `test_rules`, `test_eventbus`, `test_portability`… | fakes at edges (`FakeProvider`, `FakeClock`) |
| **integration** | real modules wired together, no mocks between them | `test_workersup` (real subprocess), `test_compute` | localhost probes allowed w/ timeout |
| **e2e** | full request path through pipeline/router | `test_capability`, `test_router` paths | deterministic fake backends only |
| **security** | adversarial probes at trust boundaries | `test_sec_lab`, `test_policy`, `test_sandbox`, `test_securelog` | attack real module surfaces |
| **compat** | schema/version/platform compatibility | `test_compat`, `test_portability` migrations | recorded fixtures, no live deps |
| **performance** | bounded-cost assertions (not wall-clock flakiness) | buffer bounds, rate limits, `MAX_*` caps | assert bounds, not timings |
| **hardware** | physical GPU/device tests | NONE in CI — manual only | never in default suite |

## Shared harness — `tests/helpers.py`

- `temp_app_dir(structure)` — isolated DataBase tree per test
- `FakeClock` — deterministic time (`advance`, `advance_to`)
- `FakeProvider` — scripted inference fake: call log, failure
  injection, availability toggle
- `make_policy()` — real `PolicyEngine` for authz-path tests
- `forall(gen, pred, n, seed)` — seeded property testing
  (counterexamples reproducible); generators `gen_int`, `gen_str`,
  `gen_json_value`

Property tests live in `test_property.py` — targets: parsers
(`intents.normalize`), serializers/redaction (`securelog._redact`,
`jsoncache`), ID generators (`kg.entity_id`), validators (`prefs`,
`eventbus` schemas, `rules` conditions), schedulers (`cpusched`).

## CI independence guarantees

- **No network**: `test_architecture.test_no_external_network_calls`
  scans test files for `urlopen`/`requests`/`socket`/`httpx`/cloud
  endpoints. Allowlist: `test_devkit.py` (localhost:11434 probes with
  1–2s timeouts that degrade gracefully — no internet).
- **No paid APIs / large models / GPUs**: hardware-tier `tools/*`
  modules are exercised only through mocks or not at all; physical
  device tests are manual-only by design.
- **Determinism**: seeded RNG everywhere; `FakeClock` for time;
  `FakeProvider` for inference. No `time.sleep`-dependent asserts.

## Coverage audit — `test_architecture.py`

- `TestModuleTestCoverage`: every `core/`, `brain/`, `compute/`,
  `ui/` module must be referenced by ≥1 test file (name-level check —
  a floor, not a substitute for assertions).
- `tools/*` exempt: hardware/OS-coupled leaf modules tested via
  integration paths or manual hardware tier.
- `TestBoundaryRules`: `archmap.check_rules` — zero error-level
  dependency violations allowed.

## Known gaps (honest list)

- `tools/*` hardware modules (media_control, cctv, iot, audio_level…)
  — no unit tests; need device mocks to test safely.
- `ui/app.py` — 4.6k-line Flet monolith; audited statically
  (`test_a11y`, `archmap`) but not runtime-tested (needs display).
- `brain/neural/*` training paths — tested with tiny tensors; no
  GPU-path coverage.
- Mutation testing: not run (no mutmut installed); property tests +
  adversarial `sec_lab` probes partially cover the same ground.
- Coverage %: not measured (no coverage dep); the module→test audit
  is the enforced floor.
