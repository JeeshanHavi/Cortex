"""core/workersup.py — fault-isolated inference worker supervisor.

Process isolation is used ONLY where it adds value: a worker crash
(segfault, OOM-kill, hang) must not take down the chat app. The protocol
is versioned JSON-lines over stdin/stdout — bounded message size,
timeouts, heartbeat, retry-with-cooldown (no crash loops), and NO
arbitrary command execution (only infer/cancel/health/shutdown verbs).

Credentials are never passed to workers — workers get model name +
prompt only; API keys stay in the parent process.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

PROTOCOL_VERSION = 1
MAX_MSG_BYTES = 4 * 1024 * 1024      # 4MB — prompts are small
VERBS = {"init", "infer", "cancel", "health", "shutdown", "diag"}
RETRY_LIMIT = 3
COOLDOWN_S = 30.0
HEARTBEAT_S = 10.0


class WorkerError(Exception):
    pass


class WorkerProc:
    """One supervised subprocess speaking JSON-lines IPC."""

    def __init__(self, cmd: List[str], name: str = "worker"):
        self.cmd = cmd
        self.name = name
        self.proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._pending: Dict[str, threading.Event] = {}
        self._results: Dict[str, Any] = {}
        self._reader: Optional[threading.Thread] = None
        self._heartbeat: Optional[threading.Thread] = None
        self._last_beat = time.time()
        self._failures = 0
        self._cooldown_until = 0.0
        self.state = "stopped"          # stopped|starting|ready|dead

    # ---------- lifecycle ----------
    def start(self, timeout: float = 15.0) -> bool:
        if time.time() < self._cooldown_until:
            raise WorkerError(
                f"cooldown until {self._cooldown_until:.0f} — "
                f"{RETRY_LIMIT} failures reached")
        try:
            self.proc = subprocess.Popen(
                self.cmd, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1)
        except Exception as e:
            self._fail()
            raise WorkerError(f"spawn failed: {e}")
        self.state = "starting"
        self._reader = threading.Thread(target=self._read_loop,
                                        daemon=True)
        self._reader.start()
        self._heartbeat = threading.Thread(target=self._beat_loop,
                                           daemon=True)
        self._heartbeat.start()
        ok = self._rpc("init", {"protocol": PROTOCOL_VERSION},
                       timeout=timeout)
        self.state = "ready" if ok else "dead"
        return self.state == "ready"

    def _fail(self) -> None:
        self._failures += 1
        self.state = "dead"
        if self._failures >= RETRY_LIMIT:
            self._cooldown_until = time.time() + COOLDOWN_S

    def stop(self) -> None:
        self.state = "stopped"
        try:
            if self.proc and self.proc.poll() is None:
                self._send({"verb": "shutdown"})
                self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass

    # ---------- IPC ----------
    def _send(self, msg: Dict[str, Any]) -> None:
        if not self.proc or self.proc.poll() is not None:
            raise WorkerError("worker not running")
        line = json.dumps(msg)
        if len(line) > MAX_MSG_BYTES:
            raise WorkerError("message exceeds size limit")
        try:
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except Exception as e:
            self._fail()
            raise WorkerError(f"write failed: {e}")

    def _read_loop(self) -> None:
        assert self.proc and self.proc.stdout
        for line in self.proc.stdout:
            try:
                if len(line) > MAX_MSG_BYTES:
                    continue
                msg = json.loads(line)
                from core.contracts import validate_worker_message
                msg = validate_worker_message(msg)
                rid = msg.get("id")
                if rid in self._pending:
                    self._results[rid] = msg
                    self._pending[rid].set()
                self._last_beat = time.time()
            except Exception:
                continue
        # stdout closed → worker died
        if self.state not in ("stopped",):
            self._fail()

    def _beat_loop(self) -> None:
        while self.state in ("starting", "ready"):
            time.sleep(HEARTBEAT_S)
            if time.time() - self._last_beat > HEARTBEAT_S * 3:
                self._fail()          # hung worker
                return

    def _rpc(self, verb: str, payload: Dict[str, Any],
             timeout: float = 60.0) -> Any:
        if verb not in VERBS:
            raise WorkerError(f"verb '{verb}' not in protocol")
        rid = uuid.uuid4().hex[:12]
        ev = threading.Event()
        self._pending[rid] = ev
        try:
            self._send({"id": rid, "verb": verb, **payload})
            if not ev.wait(timeout):
                raise WorkerError(f"{verb} timed out")
            res = self._results.pop(rid, {})
            if res.get("error"):
                raise WorkerError(str(res["error"]))
            return res.get("result")
        finally:
            self._pending.pop(rid, None)
            self._results.pop(rid, None)

    def infer(self, prompt: str, **kw) -> Any:
        return self._rpc("infer", {"prompt": prompt, **kw})

    def health(self) -> Dict[str, Any]:
        try:
            return self._rpc("health", {}, timeout=5) or {}
        except WorkerError as e:
            return {"ok": False, "error": str(e)}

    def diagnostics(self) -> Dict[str, Any]:
        return {"name": self.name, "state": self.state,
                "failures": self._failures,
                "cooldown_until": self._cooldown_until,
                "pid": self.proc.pid if self.proc else None,
                "protocol": PROTOCOL_VERSION}


# ---------- reference worker script (ships as workers/infer_worker.py) ----------
WORKER_TEMPLATE = '''"""Reference inference worker — JSON-lines IPC on stdin/stdout."""
import json, sys, time

VERBS = {"init", "infer", "cancel", "health", "shutdown", "diag"}

def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except Exception:
            continue
        rid, verb = msg.get("id"), msg.get("verb")
        if verb not in VERBS:
            _reply(rid, error="unknown verb")
            continue
        if verb == "init":
            _reply(rid, result={"ok": True, "protocol": 1})
        elif verb == "health":
            _reply(rid, result={"ok": True, "uptime_s": time.time()})
        elif verb == "infer":
            # reference: echo-length stub — real impl calls ollama
            prompt = msg.get("prompt", "")
            _reply(rid, result={"text": f"echo:{len(prompt)}",
                                "model": msg.get("model", "stub")})
        elif verb == "cancel":
            _reply(rid, result={"cancelled": True})
        elif verb == "diag":
            _reply(rid, result={"pid": __import__("os").getpid()})
        elif verb == "shutdown":
            _reply(rid, result={"bye": True})
            return

def _reply(rid, result=None, error=None):
    msg = {"id": rid}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\\n")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
'''


def ensure_worker_script() -> Path:
    """Write the reference worker script if missing — used by tests and
    optional real isolation."""
    p = Path(__file__).resolve().parent / "workers" / "infer_worker.py"
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        p.write_text(WORKER_TEMPLATE, "utf-8")
    return p


def spawn_reference() -> WorkerProc:
    script = ensure_worker_script()
    w = WorkerProc([sys.executable, str(script)], name="infer-ref")
    w.start()
    return w
