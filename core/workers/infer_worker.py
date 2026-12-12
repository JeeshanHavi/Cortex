"""Reference inference worker — JSON-lines IPC on stdin/stdout."""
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
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()

if __name__ == "__main__":
    main()
