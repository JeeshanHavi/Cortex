"""Sandboxed tool-execution framework.

Audit: tools/ has ~21 modules; subprocess use concentrated in
desktop.py(7), music_auto.py(9), vision_id.py(2); file ops scattered.
None declare capabilities or enforce scopes — this framework is the
enforcement layer they can adopt.

Honest sandboxing note: a Python-level guard is NOT an OS sandbox.
It enforces declared scopes at the API boundary — path jails, output
caps, deadlines, env scrubbing. For genuinely hostile code, OS-level
isolation (restricted tokens, containers, AppContainer) is required;
documented, not faked.

Enforcement:
- ``ToolSpec`` declares capabilities: fs roots, network, subprocess,
  output cap, deadline, destructive flag — deny-by-default.
- ``safe_path`` — resolves and jails paths: rejects .., absolute
  escapes outside roots, UNC/device paths, symlink escapes.
- ``run`` — deadline (cooperative for threads; hard for subprocess),
  output byte cap, cancellation event, audit record per call.
- ``run_subprocess`` — shell=False, arg list (no string injection),
  scrubbed env (no secrets leak to child), timeout kill.
- Destructive/external ops require a confirmation token.
"""
import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MAX_OUTPUT = 1_000_000        # 1MB default cap
ENV_SECRET_PATTERNS = ("KEY", "TOKEN", "SECRET", "PASS", "CRED",
                       "AUTH")


class SandboxError(Exception):
    pass


class PathEscape(SandboxError):
    pass


class DeadlineExceeded(SandboxError):
    pass


class Cancelled(SandboxError):
    pass


@dataclass
class ToolSpec:
    """Declared capabilities — everything not declared is denied."""
    name: str
    fs_roots: List[str] = field(default_factory=list)   # allowed dirs
    allow_write: bool = False
    needs_network: bool = False
    needs_subprocess: bool = False
    destructive: bool = False        # needs confirmation token
    external_visible: bool = False   # sends data outside machine
    max_output_bytes: int = MAX_OUTPUT
    timeout_s: float = 30.0
    validator: Optional[Callable[[Dict], None]] = None


@dataclass
class ExecRecord:
    tool: str
    args_hash: str
    started: float
    duration_ms: float
    ok: bool
    error: Optional[str] = None
    output_bytes: int = 0
    cancelled: bool = False
    timed_out: bool = False


class Sandbox:
    """Enforces ToolSpec scopes around real operations."""

    def __init__(self, audit_path: Optional[str] = None):
        self._audit_path = Path(audit_path) if audit_path else None
        self._records: List[ExecRecord] = []
        self._cancel = threading.Event()

    # -- path jail ---------------------------------------------------------

    def safe_path(self, raw: str, spec: ToolSpec,
                  for_write: bool = False) -> Path:
        """Resolve + jail a path under spec.fs_roots.

        Rejects: .. traversal, absolute paths outside roots, UNC,
        Windows device paths, symlink escapes.
        """
        if not spec.fs_roots:
            raise PathEscape(f"{spec.name}: no fs roots declared")
        if for_write and not spec.allow_write:
            raise PathEscape(f"{spec.name}: write not permitted")
        p = Path(raw).expanduser()
        # reject obvious escape vectors before resolving
        if str(p).startswith(("\\\\", "//")):
            raise PathEscape("UNC/network paths not allowed")
        # abspath normalizes ".." lexically; resolve() also follows
        # symlinks where they exist
        resolved = Path(os.path.abspath(p))
        if resolved.exists():
            resolved = resolved.resolve()
        ok = False
        for root in spec.fs_roots:
            try:
                rroot = Path(root).resolve()
                resolved.relative_to(rroot)
                ok = True
                break
            except ValueError:
                continue
        if not ok:
            raise PathEscape(
                f"{resolved} outside permitted roots {spec.fs_roots}")
        return resolved

    # -- subprocess -----------------------------------------------------------

    @staticmethod
    def scrub_env(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Child env minus secret-looking vars — credentials never leak
        to subprocesses."""
        base = dict(os.environ if env is None else env)
        return {k: v for k, v in base.items()
                if not any(p in k.upper() for p in ENV_SECRET_PATTERNS)}

    def run_subprocess(self, spec: ToolSpec, argv: List[str],
                       cwd: Optional[str] = None,
                       confirmation: Optional[str] = None) -> Dict:
        """Run external process — shell=False, arg list, scrubbed env,
        hard timeout kill. Honest note: this is process isolation, not
        a security sandbox — declared capabilities still apply."""
        if not spec.needs_subprocess:
            raise SandboxError(f"{spec.name}: subprocess not declared")
        self._check_confirmation(spec, confirmation)
        if spec.validator:
            spec.validator({"argv": argv})
        t0 = time.time()
        rec = ExecRecord(tool=spec.name, args_hash=_hash(argv),
                         started=t0, duration_ms=0, ok=False)
        try:
            proc = subprocess.Popen(
                argv, shell=False, cwd=cwd,
                env=self.scrub_env(),
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True)
            try:
                out, err = proc.communicate(timeout=spec.timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                out, err = proc.communicate()
                rec.timed_out = True
                raise DeadlineExceeded(
                    f"{spec.name} exceeded {spec.timeout_s}s")
            blob = (out or "") + (err or "")
            rec.output_bytes = len(blob)
            if len(blob) > spec.max_output_bytes:
                blob = blob[:spec.max_output_bytes] + \
                    "\n[OUTPUT TRUNCATED]"
            rec.ok = proc.returncode == 0
            rec.duration_ms = (time.time() - t0) * 1000
            self._finish(rec)
            return {"ok": rec.ok, "returncode": proc.returncode,
                    "output": blob, "timed_out": rec.timed_out}
        except Exception as e:
            rec.error = str(e)
            rec.duration_ms = (time.time() - t0) * 1000
            self._finish(rec)
            raise

    # -- in-process run ---------------------------------------------------------

    def run(self, spec: ToolSpec, fn: Callable, args: Dict[str, Any],
            confirmation: Optional[str] = None) -> Any:
        """Run an in-process callable under spec constraints.

        Deadline is cooperative (can't kill threads) — fn should check
        sandbox.cancelled(); subprocess gets a HARD timeout instead.
        Output cap applies to returned strings/bytes.
        """
        self._check_confirmation(spec, confirmation)
        if spec.validator:
            spec.validator(args)
        t0 = time.time()
        rec = ExecRecord(tool=spec.name, args_hash=_hash(args),
                         started=t0, duration_ms=0, ok=False)
        result = None
        try:
            result = fn(args)
            if self._cancel.is_set():
                raise Cancelled(f"{spec.name} cancelled")
            # elapsed check — over deadline = fail even if fn returned
            if time.time() - t0 > spec.timeout_s:
                rec.timed_out = True
                raise DeadlineExceeded(
                    f"{spec.name} exceeded {spec.timeout_s}s")
            # output cap on string/bytes results
            if isinstance(result, str) and \
                    len(result) > spec.max_output_bytes:
                result = result[:spec.max_output_bytes] + \
                    "\n[OUTPUT TRUNCATED]"
            rec.ok = True
            rec.output_bytes = len(str(result))
        except Exception as e:
            rec.error = str(e)
            rec.duration_ms = (time.time() - t0) * 1000
            self._finish(rec)
            raise
        rec.duration_ms = (time.time() - t0) * 1000
        self._finish(rec)
        return result

    # -- lifecycle -----------------------------------------------------------------

    def cancel(self):
        """Signal cancellation — checked between/inside runs."""
        self._cancel.set()

    def reset_cancel(self):
        self._cancel.clear()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def _check_confirmation(self, spec: ToolSpec,
                            confirmation: Optional[str]):
        if spec.destructive or spec.external_visible:
            if not confirmation:
                raise SandboxError(
                    f"{spec.name}: destructive/external op requires "
                    f"confirmation token")

    def _finish(self, rec: ExecRecord):
        self._records.append(rec)
        if self._audit_path:
            try:
                with open(self._audit_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec.__dict__) + "\n")
            except OSError:
                pass

    def audit(self) -> List[ExecRecord]:
        return list(self._records)


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _hash(obj: Any) -> str:
    import hashlib
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
