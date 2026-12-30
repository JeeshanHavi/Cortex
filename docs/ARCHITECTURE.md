# Cortex Architecture & Dependency Governance

Generated/maintained with `archmap.py` (AST scan — no code executed).
Regenerate: `python archmap.py` · CI gate: `python archmap.py --fail-on-error`

## Layer model

```
paths / stdlib
    |
  voice          TTS/STT — leaf, stdlib+paths only
    |
  tools          OS automation leaf modules (media, iot, web…)
    |
  compute        hardware detect, backends, scheduling, autotune
    |
  brain          NLP/DNN/memory/knowledge — 50 modules
    |
  core           orchestration: pipeline, policy, sandbox, eventbus,
                 scheduler, rules, workspaces, portability…
    |
  ui             Flet app — composition root (ui.app)
```

`core` is the composition/orchestration layer: it legitimately imports
`brain`, `tools`, and `compute` to wire subsystems together (e.g.
`core.commands` → `tools.*`, `core.pipeline` → `brain.*`). `ui.app`
is the app shell and may import everything — but new `ui.*` modules
must stay thin (see advisory `adv-ui-monolith`).

## Enforced boundary rules (`archmap.RULES`, level=error)

| rule | boundary |
|---|---|
| `no-ui-imports` | nothing imports `ui.*` — UI is top |
| `tools-no-upward` | `tools.*` ↛ `ui`/`compute`/`devkit` |
| `compute-no-ui-tools` | `compute.*` ↛ `ui`/`tools`/`devkit` |
| `brain-no-ui-tools` | `brain.*` ↛ `ui`/`tools`/`devkit` |
| `voice-stdlib-only` | `voice.*` → `paths` + stdlib only |
| `no-devkit-imports` | runtime packages ↛ `devkit` |
| `no-cycles` | no import-time cycles (module-scope imports) |

Enforced by `tests/test_architecture.py`.

## Known debt (advisory — tracked, not blocking)

- `compute.{inference_plugins,optadapters,manager}` → `brain.*`
  (compute depending on brain inverts the ideal direction; today it
  wires LLM handles into adapters — a stable interface would fix it)
- `brain.evaluation` → `compute.{monitor,settings}`
- `tools.{automated_email,music_auto}` → `brain.user_profile`
  (leaf tools coupled to user state; prefer injected config)
- `ui.app` — 4.6k-line monolith importing all layers; acceptable as
  the app shell, but new UI code belongs in `ui.tabs.*`/`ui.a11y`
- Lazy cycle: `brain.conversation → brain.self_programmer →
  brain.user_profile` — all function-level imports (cannot deadlock),
  but couples three brain modules; candidate for an interface seam

## Stable interfaces (public API surface)

New code should depend on these, not internals:

- **Inference**: `brain.llm.invoke`, `compute.manager.ComputeManager`,
  `compute.backends` adapter protocol
- **Policy/safety**: `core.policy.PolicyEngine.authorize`,
  `core.sandbox`, `core.securelog`
- **Events**: `core.eventbus.EventBus` (schema-registered only)
- **Persistence**: `core.jsoncache.load_json`, per-module JSON stores
  under `DataBase/` via `paths.DATA_DIR`
- **UI**: `ui.app` shell + `ui.tabs.*` views; `ui.a11y` helpers
- **Plugins**: `core.plugin_sdk.PluginContext` — the ONLY object
  plugins receive

## Duplicate implementations (verify before consolidating)

- `core.privacy` vs `brain.privacy` — different scopes (data-category
  inventory vs prompt-level filtering); NOT duplicates, but the names
  invite confusion — rename candidate
- `core.runtime` vs `compute.runtime` — check overlap before merging
- `__init__.py` ×9 — normal package markers, ignore

## Deprecation policy

- Public interfaces above are stable; changes require updating this
  doc + callers in the same change.
- Internal helpers (leading `_`) may change freely.
- Before consolidating "duplicate" modules: diff behavior, keep the
  one with broader test coverage, re-export the old name for one
  release, then remove.
