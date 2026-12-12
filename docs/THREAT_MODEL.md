# Cortex Threat Model

Generated data lives in `core/sec_lab.py` (`SecLab`). Run
`SecLab().run_all()` + `.report()` before every release and after any
change to **permissions, tool execution, networking, serialization, or
credential handling**.

> A green security suite does **not** prove the application is secure.
> It verifies specific mitigations against specific probes. Residual
> risks below are real and unresolved.

## Assets
User files & conversations · API keys/secrets (vault) · model weights ·
plugin directory · host OS resources · internal network · user privacy.

## Trust boundaries
user→model · untrusted content→context · tool→policy ·
disk→process (deserialization) · secrets→logs/env · download→install ·
local→cloud.

## Entry points & sensitive ops
chat input, tool args, file paths, plugin manifests, update payloads,
checkpoint loads, subprocess calls, network egress, settings changes,
credential access — all deny-by-default via `core.policy`.

## Threats (12 registered, STRIDE-mapped)
See `SecLab.threats` — authz bypass, path traversal, indirect/direct
injection, unsafe deserialization, credential leakage, malicious
plugin, network egress, resource exhaustion, stale approvals, PII
egress. Each carries mitigation + residual risk + regression test ref.

## Key residual risks (honest)
- Python sandbox is API-boundary enforcement, **not an OS sandbox** —
  hostile code needs AppContainer/containers.
- Plugin signing is HMAC (symmetric) — no PKI; key compromise =
  full trust compromise.
- Injection can mislead *generation quality* even when authority is
  bounded — isolation bounds what content can DO, not what it can SAY.
- TOCTOU symlink races between `safe_path` check and actual use.
- Novel secret formats evade regex redaction.
- `guard()` only protects wired entry points — unwired tools bypass.
- Clock skew affects approval TTL checks.
- Memory exhaustion not covered by output byte caps.

## Triage
Severity: critical/high/medium/low/info. Probe failure = finding;
reproduce via `SecLab().run_all()`, fix, add regression test under
`tests/test_*.py`, re-run. Track block-rate AND legit-task success so
defenses don't silently break normal functionality.
