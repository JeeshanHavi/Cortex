# Releasing Cortex

## Pipeline stages (`.github/workflows/ci.yml`)

| stage | job | runs | contents |
|---|---|---|---|
| fast | `fast` | every push/PR, win+ubuntu × py3.11/3.12 | compileall, `archmap --fail-on-error`, full unittest suite, clean-env import test |
| security | `security` | every push | pip-audit (pinned 2.7.3, report-only), secret-pattern scan, sec_lab/policy/sandbox/securelog tests |
| integration | `integration` | after fast | failinject, migrate, workersup, rules, support — fake providers only |
| package | `package` | after fast | `release.py build --channel alpha`, `verify`, no-secrets assertion, upload artifact |
| hardware | `hardware` | **manual `workflow_dispatch` only** | real GPU/ollama probes on windows-latest |

Fast jobs never download models, call paid APIs, or touch GPUs.
Hardware validation is a separate manual stage — CI artifacts
explicitly do NOT claim it.

## Versioning

`VERSION` holds semver (`MAJOR.MINOR.PATCH`).

```
python release.py version          # show
python release.py bump patch       # or minor|major — edits VERSION
```

## Building an artifact

```
python release.py build --channel alpha
# dist/cortex-<ver>-<channel>-<platform>.zip + SHA256SUMS.txt
```

Artifact = source zip + `release_manifest.json` (per-file sha256,
version, channel, claims) + `RELEASE_NOTES.md`.

**Never shipped**: `DataBase/` entirely (api.txt keys, profiles,
memories — user data), `.git`, caches, `__pycache__`, binaries/models
(`.pt/.pth/.gguf/.onnx/.exe`), IDE dirs, `.env`/`secrets.json`.
`tests/` IS included — it backs the automated-tests claim.

Verify integrity anytime:

```
python release.py verify dist/cortex-*.zip
python release.py list             # all artifacts in dist/
```

## Channels & staged release

- `alpha` — CI builds on every merge; may be unstable
- `beta` — feature-complete candidate; soak before stable
- `stable` — release; previous artifact retained in `dist/` for
  rollback (`python release.py rollback-target <current-artifact>`)

Rollback procedure: identify previous artifact via `rollback-target`,
re-point users/updater to it. `core/updater.py` already verifies
HMAC-signed plugin updates; release artifacts use the same
symmetric-key model — **integrity, not authenticity**.

## Credentials & signing

- `CORTEX_RELEASE_KEY` env var → optional HMAC-SHA256 manifest
  signature. Read from env only, never printed, never committed.
- CI does not set it by default — unsigned alpha artifacts are the
  norm; signing is opt-in per release.
- No tokens/keys in workflow files, logs, or artifacts. The
  `package` job asserts no `DataBase/`/`api.txt` entries exist in
  the zip before upload.

## Claims tiers (honesty contract)

Every `release_manifest.json` records which validation tiers ran:

- `automated_tests` — unittest suite incl. contracts/property tests
- `simulated_backends` — fake-provider/resilience tests
- `hardware_validated` — physical GPU/device checks (**manual only**;
  CI never sets this true)

Release notes list PASS/not-run per tier. A release may not claim
hardware validation without a manual `hardware` job run recorded
here.

## Local check before release

```
python -m compileall -q core brain compute tools voice ui tests
python archmap.py --fail-on-error
python -m unittest discover -s tests -p "test_*.py"
python -m unittest tests.test_cleanenv -v
python release.py build --channel beta \
    --claims-json claims.json        # {"automated_tests": true, ...}
python release.py verify dist/cortex-*-beta-*.zip
```

## Clean-environment guarantee

`tests/test_cleanenv.py` runs the safety floor (`policy`,
`contracts`, `migrate`, `securelog`, `prefs`, `secrets`) in a
subprocess with `torch`/`flet`/`numpy`/`requests`/`psutil`/`cv2`/`PIL`
import-blocked — the core must start and enforce policy with zero
optional accelerator packages installed.
