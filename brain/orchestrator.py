"""Policy-driven inference orchestration.

Sits in front of ``llm.invoke``: decides *which providers are eligible and
in what order* for a given request, using live signals — privacy policy,
quality profile, network reachability, memory pressure, observed latency,
and a per-provider failure circuit breaker.

Privacy and performance are deliberately separate:
- ``brain.privacy`` / profile ``allow_cloud=False`` → hard boundary, cloud
  providers are removed from the chain entirely (never merely deprioritised).
- ``brain.policies`` profiles → ordering/preference only.

Parallel local+cloud execution is OPT-IN ONLY (``parallel=True``) and still
subject to the privacy boundary — it is never the default because it doubles
cost and can leak prompts to cloud.
"""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from brain import llm, policies, privacy

_NET_CACHE: Dict[str, Any] = {"ok": None, "ts": 0.0}
_NET_TTL = 30.0
_RATE: Dict[str, Dict[str, float]] = {}   # provider -> {fails, open_until}
_RATE_LOCK = threading.Lock()
_RATE_THRESHOLD = 3                        # consecutive failures → open
_RATE_COOLDOWN = 60.0                      # seconds
_MEM_PRESSURE_MB = 700                     # free RAM below → pressure


@dataclass
class RoutingDecision:
    task_kind: str
    policy: str
    chain: List[str] = field(default_factory=list)
    primary: str = ""
    reason: str = ""
    signals: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def describe(self) -> str:
        return (f"[{self.policy}/{self.task_kind}] primary="
                f"{self.primary or '—'} chain={self.chain or '—'} "
                f"({self.reason})")


def _cloud_hosts() -> List[str]:
    hosts = []
    for key, p in llm.PROVIDERS.items():
        if p.get("local"):
            continue
        base = (p.get("base_url") or "").strip()
        if base:
            host = urllib.parse.urlparse(base).hostname
            if host:
                hosts.append(host)
    return hosts


def network_ok(timeout: float = 1.5) -> bool:
    """Cached reachability probe for cloud provider hosts (TCP connect)."""
    now = time.time()
    if _NET_CACHE["ok"] is not None and now - _NET_CACHE["ts"] < _NET_TTL:
        return _NET_CACHE["ok"]
    ok = False
    for host in _cloud_hosts()[:2]:
        try:
            with socket.create_connection((host, 443), timeout=timeout):
                ok = True
                break
        except OSError:
            continue
    _NET_CACHE.update(ok=ok, ts=now)
    return ok


def _free_mb() -> Optional[int]:
    try:
        from core import governor
        return governor.status().get("free_mb")
    except Exception:
        return None


def _provider_open(key: str) -> bool:
    """Circuit breaker: True while provider is in failure cooldown."""
    with _RATE_LOCK:
        st = _RATE.get(key)
        return bool(st and st.get("open_until", 0) > time.time())


def record_success(key: str) -> None:
    with _RATE_LOCK:
        _RATE.pop(key, None)


def record_failure(key: str) -> None:
    with _RATE_LOCK:
        st = _RATE.setdefault(key, {"fails": 0, "open_until": 0.0})
        st["fails"] = st.get("fails", 0) + 1
        if st["fails"] >= _RATE_THRESHOLD:
            st["open_until"] = time.time() + _RATE_COOLDOWN
            st["fails"] = 0


def _observed_latency(key: str) -> Optional[float]:
    """Median-ish avg latency for a provider from execution records."""
    try:
        from brain import execution
        recs = [r for r in execution.read_records(limit=200)
                if r.get("provider") and r.get("ok")
                and r.get("latency_ms") is not None]
        # match by provider label — records store label not key
        label = llm.PROVIDERS.get(key, {}).get("label", key)
        vals = [r["latency_ms"] for r in recs
                if r.get("provider") == label
                and r.get("latency_ms") is not None]
        return sum(vals) / len(vals) if vals else None
    except Exception:
        return None


def decide(task_kind: str = "chat",
           settings: Optional[Dict[str, Any]] = None,
           prefer: str = "") -> RoutingDecision:
    """Compute the provider chain for a request.

    Order: privacy boundary → rate-limit filter → policy preference →
    latency/network/memory signals.
    """
    s = settings or llm.load_settings()
    profile = policies.profile_for(task_kind or "chat")
    base_chain = llm._provider_chain(s)

    signals: Dict[str, Any] = {}
    reasons: List[str] = []

    # 1) Privacy boundary — hard filter, never reorder-around.
    try:
        offline = privacy.offline()
    except Exception:
        offline = False
    allow_cloud = bool(profile.get("allow_cloud", True)) and not offline
    if not allow_cloud:
        base_chain = [k for k in base_chain if llm.PROVIDERS[k].get("local")]
        reasons.append("privacy:local-only")
    signals["offline"] = offline
    signals["allow_cloud"] = allow_cloud

    # 2) Rate-limit circuit breaker — drop providers in cooldown.
    before = len(base_chain)
    base_chain = [k for k in base_chain if not _provider_open(k)]
    if len(base_chain) < before:
        reasons.append("rate-limit:cooldown")

    # 3) Policy preference — local-first ordering.
    if profile.get("prefer_local"):
        base_chain = sorted(
            base_chain,
            key=lambda k: 0 if llm.PROVIDERS[k].get("local") else 1)
        reasons.append("policy:local-first")

    # 4) Network signal — demote (not remove) cloud when unreachable,
    #    but only when a local alternative exists.
    has_local = any(llm.PROVIDERS[k].get("local") for k in base_chain)
    has_cloud = any(not llm.PROVIDERS[k].get("local") for k in base_chain)
    if has_cloud and has_local:
        signals["network"] = network_ok()
        if not signals["network"]:
            base_chain = sorted(
                base_chain,
                key=lambda k: 0 if llm.PROVIDERS[k].get("local") else 1)
            reasons.append("network:cloud-unreachable→local-first")

    # 5) Memory pressure — prefer cloud-first ONLY when cloud allowed and
    #    local inference would compete for scarce RAM. Local-only stays.
    free = _free_mb()
    signals["free_mb"] = free
    if free is not None and free < _MEM_PRESSURE_MB and allow_cloud \
            and has_local and has_cloud:
        base_chain = sorted(
            base_chain,
            key=lambda k: 1 if llm.PROVIDERS[k].get("local") else 0)
        reasons.append(f"memory-pressure:{free}MB→cloud-first")

    # 6) Observed latency — when profile prefers fast, order eligible
    #    providers by measured avg latency (missing data keeps position).
    if profile.get("prefer_fast") and len(base_chain) > 1:
        def _lat(k):
            v = _observed_latency(k)
            return v if v is not None else float("inf")
        base_chain = sorted(base_chain, key=_lat)
        reasons.append("policy:latency-ordered")

    # 7) Explicit user/provider pin still wins for position 0.
    if prefer and prefer in base_chain:
        base_chain.remove(prefer)
        base_chain.insert(0, prefer)
        reasons.append(f"user-pin:{prefer}")

    primary = base_chain[0] if base_chain else ""
    return RoutingDecision(
        task_kind=task_kind or "chat",
        policy=profile.get("name", "balanced"),
        chain=base_chain, primary=primary,
        reason="; ".join(reasons) or "default-order",
        signals=signals)


def execute(prompt: str, task_kind: str = "chat",
            settings: Optional[Dict[str, Any]] = None,
            on_chunk=None, parallel: bool = False,
            prefer: str = "") -> Dict[str, Any]:
    """Route + invoke. Returns {text, provider_key, decision, fallback}.

    ``parallel=True`` is explicit opt-in: runs local+cloud concurrently and
    returns the first success — documented cost/privacy trade-off, still
    bounded by the privacy chain (cloud only if allow_cloud).
    """
    s = settings or llm.load_settings()
    dec = decide(task_kind, s, prefer=prefer)

    def _attempt(key):
        return key, llm.invoke(prompt, settings=s, task_kind=task_kind,
                              on_chunk=on_chunk, chain=[key])

    if parallel and len(dec.chain) > 1:
        # Explicit opt-in only. First success wins; loser is ignored
        # (threads can't be killed — documented limitation).
        results = {}
        with ThreadPoolExecutor(max_workers=2) as ex:
            futs = {ex.submit(_attempt, k): k for k in dec.chain[:2]}
            for f in as_completed(futs, timeout=300):
                try:
                    k, text = f.result()
                    results[k] = text
                    for other in futs:
                        if not other.done():
                            other.cancel()
                    break
                except Exception:
                    continue
        if results:
            key = next(iter(results))
            record_success(key)
            _log_decision(dec, key, True)
            return {"text": results[key], "provider_key": key,
                    "decision": dec, "fallback": False,
                    "parallel": True}

    errors = []
    last_key = ""
    for key in dec.chain:
        last_key = key
        try:
            _, text = _attempt(key)
            record_success(key)
            _log_decision(dec, key, True)
            return {"text": text, "provider_key": key,
                    "decision": dec, "fallback": key != dec.primary}
        except Exception as e:
            record_failure(key)
            errors.append(
                f"{llm.PROVIDERS.get(key, {}).get('label', key)}: {e}")
            try:
                from core import events
                events.warning("orchestrator", "provider_failed",
                               f"{key}: {str(e)[:200]}")
            except Exception:
                pass
    _log_decision(dec, last_key, False, "; ".join(errors)[:300])
    return {"text": "", "provider_key": "", "decision": dec,
            "fallback": False, "error": " | ".join(errors)}


def _log_decision(dec: RoutingDecision, used: str, ok: bool,
                  error: str = "") -> None:
    """Persist the routing decision for observability."""
    try:
        from brain import execution
        execution.record(
            task_kind=dec.task_kind,
            provider=used or "none",
            policy=dec.policy,
            reason=dec.describe() + (f" used={used}" if used else "")
            + (f" ERR:{error}" if error else ""),
            ok=ok, error=error,
            extra={"chain": dec.chain, "signals": dec.signals})
    except Exception:
        pass
