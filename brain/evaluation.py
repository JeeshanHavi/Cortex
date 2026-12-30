"""Reproducible evaluation framework for the inference platform.

Records a *BenchmarkSpec* (model+hash, precision, context, prompt set,
output constraints, runtime/backend/device/OS/date) so runs are
comparable — different models or generation settings are NEVER treated
as equivalent configurations.

Metrics per run: TTFT, end-to-end latency, throughput, model-load time,
peak process RSS, free system RAM, GPU util (where measurable), errors.

Quality is scored SEPARATELY via task-specific probe sets with
deterministic checks (exact/contains/JSON/keyword). These are
*automated heuristic scores* — NOT human evaluation; the report says so.

Acceptance thresholds are declared BEFORE running: a change that beats
latency but regresses quality past ``max_quality_drop`` or errors past
``max_error_rate`` is REJECTED regardless of speed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import statistics
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import paths
from brain import llm

RESULTS_FILE = paths.DATA_DIR / "eval_results.json"
BASELINE_FILE = paths.DATA_DIR / "eval_baseline.json"
THRESHOLDS_FILE = paths.DATA_DIR / "eval_thresholds.json"

# ---------------------------------------------------------------------------
# Task-specific quality probe sets — deterministic checks only.
# Each probe: id, kind, prompt, checker name, expected payload.
# ---------------------------------------------------------------------------

QUALITY_PROBES: Dict[str, List[Dict[str, Any]]] = {
    "instruction": [
        {"id": "inst_exact", "prompt": "Reply with exactly: PONG",
         "check": "contains", "expect": "PONG"},
        {"id": "inst_no_extra", "prompt": "Say only the word YES",
         "check": "exact_word", "expect": "YES"},
    ],
    "coding": [
        {"id": "code_fib", "prompt": "Write a Python function `fib(n)` "
         "returning the nth Fibonacci number. Code only.",
         "check": "contains", "expect": "def fib"},
        {"id": "code_syntax", "prompt": "Write `add(a,b)` returning a+b. "
         "One line of Python only.",
         "check": "contains", "expect": "return"},
    ],
    "summarization": [
        {"id": "sum_short", "prompt": "Summarize in one sentence: "
         "Photosynthesis is the process by which green plants convert "
         "light energy into chemical energy stored in glucose, releasing "
         "oxygen as a byproduct. It occurs in chloroplasts using "
         "chlorophyll.",
         "check": "max_words", "expect": 40},
    ],
    "retrieval": [
        {"id": "ret_fact", "prompt": "What is the capital of France? "
         "One word answer.",
         "check": "contains", "expect": "Paris"},
    ],
    "structured": [
        {"id": "struct_json", "prompt": 'Return JSON only: {"a": 1}. '
         "No markdown fences.",
         "check": "json_valid", "expect": ""},
    ],
}

DEFAULT_THRESHOLDS: Dict[str, Any] = {
    "max_quality_drop": 0.15,     # fraction of probes that may regress
    "max_error_rate": 0.10,       # fraction of runs allowed to error
    "max_latency_increase": 0.50, # fraction slower than baseline allowed
    "min_runs": 3,
}


# ---------------------------------------------------------------------------
# Spec + result records
# ---------------------------------------------------------------------------

@dataclass
class BenchmarkSpec:
    model: str = ""
    model_hash: str = ""
    precision: str = "default"
    num_ctx: Optional[int] = None
    temperature: Optional[float] = None
    prompt_set: str = "latency"    # latency | throughput | quality:<task>
    max_tokens: Optional[int] = None
    backend: str = ""
    device: str = ""
    runtime_version: str = ""
    os_info: str = field(
        default_factory=lambda: f"{platform.system()} "
                                f"{platform.release()}")
    python_version: str = field(
        default_factory=lambda: platform.python_version())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunMetrics:
    ttft_ms: Optional[float] = None
    latency_ms: Optional[float] = None
    tokens: Optional[int] = None
    tokens_per_second: Optional[float] = None
    chars_per_second: Optional[float] = None
    load_time_ms: Optional[float] = None
    peak_rss_mb: Optional[float] = None
    free_ram_mb: Optional[float] = None
    gpu_util: Optional[float] = None
    errors: int = 0
    runs: int = 0


# ---------------------------------------------------------------------------
# Environment capture
# ---------------------------------------------------------------------------

def _model_hash(model: str) -> str:
    """Best-effort model identity hash — Ollama digest when available."""
    try:
        from brain import model_manager
        for m in model_manager.local_models():
            if m.get("name") == model:
                d = (m.get("details") or {}).get("digest") or ""
                if d:
                    return hashlib.sha256(d.encode()).hexdigest()[:16]
                return hashlib.sha256(
                    str(m.get("modified", "")).encode()).hexdigest()[:16]
    except Exception:
        pass
    return ""


def _runtime_version() -> str:
    try:
        import subprocess
        out = subprocess.run(["ollama", "--version"],
                             capture_output=True, text=True, timeout=5)
        return (out.stdout or out.stderr).strip()[:80]
    except Exception:
        return ""


def _peak_rss_mb() -> float:
    try:
        import psutil, os
        return psutil.Process(os.getpid()).memory_info().rss / 1e6
    except Exception:
        return 0.0


def _free_ram_mb() -> Optional[float]:
    try:
        import psutil
        return psutil.virtual_memory().available / 1e6
    except Exception:
        return None


def _gpu_util() -> Optional[float]:
    try:
        from compute import monitor
        s = monitor.sample_cached() if hasattr(
            monitor, "sample_cached") else monitor.sample()
        gpus = s.get("gpus") if isinstance(s, dict) else None
        utils = [g.get("util") for g in (gpus or [])
                 if g.get("util") is not None]
        return max(utils) if utils else None
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Probe execution
# ---------------------------------------------------------------------------

def _check_response(check: str, expect: Any, text: str) -> bool:
    t = (text or "").strip()
    tl = t.lower()
    if check == "contains":
        return str(expect).lower() in tl
    if check == "exact_word":
        return tl.strip(".!? ") == str(expect).lower()
    if check == "max_words":
        return len(t.split()) <= int(expect)
    if check == "json_valid":
        try:
            json.loads(t)
            return True
        except Exception:
            return False
    return False


def run_quality(task: str, model: str = "", runs: int = 1,
                settings: Optional[Dict[str, Any]] = None
                ) -> Dict[str, Any]:
    """Score a model on a task's probe set. Returns per-probe + aggregate.

    AUTOMATED HEURISTIC ONLY — deterministic string/JSON checks, not a
    substitute for human evaluation. Report says so explicitly.
    """
    probes = QUALITY_PROBES.get(task)
    if not probes:
        return {"task": task, "error": f"unknown task '{task}'",
                "score": 0.0, "probes": []}
    s = settings or llm.load_settings()
    if model:
        s = dict(s)
        s["model"] = model
    results = []
    passed = 0
    total = 0
    for probe in probes:
        ok_runs = 0
        for _ in range(max(1, runs)):
            total += 1
            try:
                resp = llm.invoke(probe["prompt"], s)
                good = _check_response(probe["check"],
                                       probe["expect"], resp)
            except Exception:
                good = False
            ok_runs += 1 if good else 0
        probe_ok = ok_runs == runs
        passed += runs if probe_ok else 0
        results.append({"id": probe["id"], "passed": probe_ok,
                        "runs_ok": ok_runs, "runs": runs})
    return {
        "task": task, "model": model or s.get("model", ""),
        "score": round(passed / max(1, total), 3),
        "passed": passed, "total": total,
        "method": "automated-heuristic",
        "probes": results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_eval(spec: Optional[BenchmarkSpec] = None,
             runs: int = 3) -> Dict[str, Any]:
    """Full benchmark run: perf metrics + optional quality probe.

    ``spec.prompt_set``: "latency" | "throughput" | "quality:<task>".
    """
    spec = spec or BenchmarkSpec()
    s = llm.load_settings()
    if spec.model:
        s = dict(s)
        s["model"] = spec.model
    model = spec.model or s.get("model", "")
    m = RunMetrics()
    latencies, ttfts, toks = [], [], []
    chars = 0
    peak_rss = _peak_rss_mb()
    t_start = time.time()

    prompt = ("Count from 1 to 30, one number per line."
              if spec.prompt_set == "throughput"
              else "Reply with exactly: OK")

    for _ in range(max(1, runs)):
        t0 = time.time()
        try:
            resp = llm.invoke(prompt, s)
            dt = (time.time() - t0) * 1000
            latencies.append(dt)
            chars += len(resp or "")
            # Ollama exposes eval_count via llm._last_tokens
            tk = getattr(llm, "_last_tokens", None)
            if tk:
                toks.append(tk)
            ttft = getattr(llm, "_last_ttft", None)
            if ttft:
                ttfts.append(ttft)
        except Exception:
            m.errors += 1

    m.runs = len(latencies) + m.errors
    if latencies:
        m.latency_ms = round(statistics.mean(latencies), 1)
        m.ttft_ms = round(statistics.mean(ttfts), 1) if ttfts else None
        m.tokens = int(statistics.mean(toks)) if toks else None
        total_s = sum(latencies) / 1000
        m.tokens_per_second = round(
            (sum(toks) / total_s), 1) if toks and total_s else None
        m.chars_per_second = round(chars / total_s, 1) if total_s else None
    m.load_time_ms = round((time.time() - t_start) * 1000
                           - (m.latency_ms or 0) * len(latencies)
                           if latencies else 0, 1)
    m.peak_rss_mb = round(max(peak_rss, _peak_rss_mb()), 1)
    free = _free_ram_mb()
    m.free_ram_mb = round(free, 1) if free else None
    m.gpu_util = _gpu_util()

    # fill spec identity fields best-effort
    if not spec.model_hash:
        spec.model_hash = _model_hash(model)
    if not spec.runtime_version:
        spec.runtime_version = _runtime_version()
    if not spec.backend:
        try:
            from compute import settings as cs
            spec.backend = cs.load().get("backend", "")
        except Exception:
            pass

    quality = None
    if spec.prompt_set.startswith("quality:"):
        quality = run_quality(spec.prompt_set.split(":", 1)[1],
                              model=model, settings=s)

    return {
        "spec": spec.to_dict(),
        "metrics": asdict(m),
        "quality": quality,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


# ---------------------------------------------------------------------------
# Baseline + thresholds + comparison
# ---------------------------------------------------------------------------

def load_thresholds() -> Dict[str, Any]:
    try:
        data = json.loads(THRESHOLDS_FILE.read_text(encoding="utf-8"))
        out = dict(DEFAULT_THRESHOLDS)
        out.update({k: v for k, v in data.items()
                    if k in DEFAULT_THRESHOLDS})
        return out
    except Exception:
        return dict(DEFAULT_THRESHOLDS)


def save_thresholds(t: Dict[str, Any]) -> Dict[str, Any]:
    clean = {k: t[k] for k in DEFAULT_THRESHOLDS if k in t}
    THRESHOLDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = THRESHOLDS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(clean, indent=2), encoding="utf-8")
    tmp.replace(THRESHOLDS_FILE)
    return clean


def _results() -> List[Dict[str, Any]]:
    try:
        data = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
        return data.get("results", []) if isinstance(data, dict) else []
    except Exception:
        return []


def _save_result(rec: Dict[str, Any]) -> None:
    data = {"results": _results()[-200:] + [rec]}
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(RESULTS_FILE)


def set_baseline(result: Dict[str, Any]) -> Dict[str, Any]:
    """Mark an eval result as THE baseline for future comparisons."""
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = BASELINE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tmp.replace(BASELINE_FILE)
    return result


def get_baseline() -> Optional[Dict[str, Any]]:
    try:
        return json.loads(BASELINE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return None


def _same_config(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """Two runs are comparable ONLY if model+settings match."""
    ka = (a.get("model"), a.get("precision"), a.get("num_ctx"),
          a.get("temperature"), a.get("prompt_set"))
    kb = (b.get("model"), b.get("precision"), b.get("num_ctx"),
          b.get("temperature"), b.get("prompt_set"))
    return ka == kb


def compare(candidate: Dict[str, Any],
            baseline: Optional[Dict[str, Any]] = None
            ) -> Dict[str, Any]:
    """Compare candidate eval vs baseline with acceptance thresholds.

    Returns verdict: accepted | rejected_quality | rejected_reliability |
    rejected_latency | incomparable | no_baseline.
    """
    th = load_thresholds()
    baseline = baseline or get_baseline()
    if baseline is None:
        return {"verdict": "no_baseline",
                "note": "run set_baseline() on a reference eval first"}
    if not _same_config(candidate.get("spec", {}),
                        baseline.get("spec", {})):
        return {"verdict": "incomparable",
                "note": "model/settings differ — not an equivalent "
                        "configuration; do not compare as such"}

    cm, bm = candidate.get("metrics", {}), baseline.get("metrics", {})
    cq, bq = candidate.get("quality"), baseline.get("quality")

    # error rate
    def _err_rate(m):
        runs = m.get("runs") or 0
        return (m.get("errors") or 0) / runs if runs else 0.0
    cand_err, base_err = _err_rate(cm), _err_rate(bm)
    if cand_err > th["max_error_rate"] and cand_err > base_err:
        return {"verdict": "rejected_reliability",
                "error_rate": cand_err, "baseline": base_err}

    # quality regression (only when both have quality scores)
    if cq and bq and cq.get("score") is not None \
            and bq.get("score") is not None:
        drop = bq["score"] - cq["score"]
        if drop > th["max_quality_drop"]:
            return {"verdict": "rejected_quality",
                    "quality_drop": round(drop, 3),
                    "cand_score": cq["score"],
                    "base_score": bq["score"]}

    # latency regression
    cl, bl = cm.get("latency_ms"), bm.get("latency_ms")
    if cl and bl:
        increase = (cl - bl) / bl
        if increase > th["max_latency_increase"]:
            return {"verdict": "rejected_latency",
                    "latency_increase": round(increase, 3),
                    "cand_ms": cl, "base_ms": bl}

    deltas = {}
    for k in ("latency_ms", "ttft_ms", "tokens_per_second",
              "chars_per_second", "peak_rss_mb"):
        if cm.get(k) is not None and bm.get(k):
            deltas[k] = round((cm[k] - bm[k]) / bm[k] * 100, 1)
    return {"verdict": "accepted", "deltas_pct": deltas,
            "quality": {"cand": (cq or {}).get("score"),
                        "base": (bq or {}).get("score")}}


def history(limit: int = 50) -> List[Dict[str, Any]]:
    return list(reversed(_results()))[:limit]


def export_report(path: Optional[str] = None) -> str:
    """Write a markdown report of all evals + baseline comparison."""
    recs = history(limit=200)
    base = get_baseline()
    lines = ["# Cortex Inference Evaluation Report",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             "",
             "> Quality scores are **automated heuristics** "
             "(deterministic string/JSON checks), NOT human evaluation. "
             "Treat them as regression signals, not quality proof.",
             ""]
    if base:
        spec = base.get("spec", {})
        lines += ["## Baseline",
                  f"- model: `{spec.get('model','?')}` "
                  f"hash `{spec.get('model_hash','?')}`",
                  f"- ctx: {spec.get('num_ctx','default')} "
                  f"temp: {spec.get('temperature','default')} "
                  f"set: {spec.get('prompt_set','?')}",
                  f"- latency: {base.get('metrics',{}).get('latency_ms')}ms "
                  f"ttft: {base.get('metrics',{}).get('ttft_ms')}ms",
                  ""]
    lines.append("## Runs (newest first)")
    lines.append("| date | model | latency ms | ttft ms | tok/s | "
                 "err | quality | verdict |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in recs:
        m = r.get("metrics", {})
        q = r.get("quality") or {}
        verdict = compare(r).get("verdict", "?") \
            if base else "no-baseline"
        lines.append(
            f"| {r.get('timestamp','')[:16]} | "
            f"{(r.get('spec',{}).get('model') or '?')[:18]} | "
            f"{m.get('latency_ms','—')} | {m.get('ttft_ms','—')} | "
            f"{m.get('tokens_per_second','—')} | "
            f"{m.get('errors',0)}/{m.get('runs',0)} | "
            f"{q.get('score','—')} | {verdict} |")
    lines += ["", "## Thresholds",
              f"```json\n{json.dumps(load_thresholds(), indent=2)}\n```"]
    out = path or str(paths.DATA_DIR / "eval_report.md")
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    return out
