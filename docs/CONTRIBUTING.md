# Contributing

## Ground rules

- **Honesty over polish** — if something is simulated, untested, or
  device-dependent, say so in code/docs/tests. `CAPABILITIES.md`
  tracks the status of every major feature.
- **No silent failure** — exceptions get `securelog` records;
  recoverable originals get quarantined, never overwritten
  (`core.migrate`, `core.securelog`).
- **Security boundary is real** — anything touching files/network/
  credentials goes through `core.policy` + `core.sandbox`. Deny by
  default.

## Workflow

```bash
python -m unittest discover -s tests    # ~90s full suite
python archmap.py check                  # architecture rules
python docs_gen.py                       # regenerate docs
python docs_gen.py && git diff docs/     # docs-drift check
```

New code needs tests in `tests/` (`test_<module>.py` convention).
Shared fixtures live in `tests/helpers.py`. Property tests use
`forall()` — no hypothesis dependency.

## Before submitting

- [ ] `python -m unittest` green (no skips hiding real failures)
- [ ] `archmap check` clean (no new layering violations)
- [ ] Docs regenerated if public interfaces changed
- [ ] New capability marked honestly in `docs_gen.py` CAPABILITIES
- [ ] Secrets never committed — `DataBase/api.txt`, `.env` are
      gitignored and release-excluded

## Architecture constraints

See `docs/ARCHITECTURE.md` (enforced rules) and `docs/MAP.md`
(generated module map). Key ones: `ui.*` may not import `compute.*`
directly; `core.*` may not import `ui.*`; `tools.*` reach hardware
only via tool interfaces.

## Debugging

- `python devkit.py logs` — tail `DataBase/cortex_security.jsonl`
- `python devkit.py status` — subsystem probe summary
- `core.support.diagnose()` / `SupportBundle` — user-facing diag
- `brain.debugviz` — routing/pipeline visualization
- Contract violations raise `core.contracts.ContractError` with
  dotted field paths — read the path, it names the boundary
