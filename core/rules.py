"""User-configurable rules & event automations.

Rules are trigger -> conditions -> actions. The engine is UI-free:
``tick()`` and ``handle_event()`` can be driven by any scheduler,
and execution goes through an injectable governor hook so it
respects the shared resource limits.

The safety model:

- Actions come from a closed set; anything touching files, network,
  or commands goes through ``core.policy`` authorization at
  execution time.
- Rules created from ``source="model_output"`` can't contain
  privileged actions and start disabled, so untrusted model output
  can't quietly arm automations.
- Loop prevention: bounded evaluation per tick, per-rule cooldown,
  a global rate cap, and events fired by rule actions can't
  retrigger rules.
- ``explain()`` and ``dry_run()`` show exactly why a rule did or
  didn't match.
"""
import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

TRIGGER_KINDS = {"event", "interval", "manual", "resource"}
ACTION_KINDS = {"log", "notify", "command", "webhook", "write_file"}
PRIVILEGED_ACTIONS = {"webhook", "write_file", "command"}
OPS = {"eq", "ne", "gt", "gte", "lt", "lte", "contains",
       "not_contains", "exists", "missing", "matches"}
MAX_CONDITIONS = 8
MAX_RULES_EVAL_PER_TICK = 200
DEFAULT_COOLDOWN_S = 5.0
MAX_FIRES_PER_MIN = 30
HISTORY_MAX = 200


class RuleError(Exception):
    pass


@dataclass
class Condition:
    field: str                       # dotted path into payload, e.g. "payload.level"
    op: str = "eq"
    value: Any = None

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Condition(d["field"], d.get("op", "eq"), d.get("value"))


@dataclass
class Action:
    kind: str                        # log|notify|command|webhook|write_file
    params: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

    @staticmethod
    def from_dict(d):
        return Action(d["kind"], d.get("params", {}))


@dataclass
class Rule:
    id: str
    name: str
    trigger: Dict[str, Any]          # {kind, event?, every_s?, metric?, cmp?, threshold?}
    conditions: List[Condition] = field(default_factory=list)
    actions: List[Action] = field(default_factory=list)
    enabled: bool = True
    cooldown_s: float = DEFAULT_COOLDOWN_S
    max_fires: Optional[int] = None  # lifetime cap
    source: str = "user"             # user|model_output|plugin|import
    created: float = field(default_factory=time.time)
    fires: int = 0
    last_fired: float = 0.0

    def to_dict(self):
        return {
            "id": self.id, "name": self.name, "trigger": self.trigger,
            "conditions": [c.to_dict() for c in self.conditions],
            "actions": [a.to_dict() for a in self.actions],
            "enabled": self.enabled, "cooldown_s": self.cooldown_s,
            "max_fires": self.max_fires, "source": self.source,
            "created": self.created, "fires": self.fires,
            "last_fired": self.last_fired}

    @staticmethod
    def from_dict(d):
        return Rule(
            id=d["id"], name=d["name"], trigger=d["trigger"],
            conditions=[Condition.from_dict(c) for c in d.get("conditions", [])],
            actions=[Action.from_dict(a) for a in d.get("actions", [])],
            enabled=d.get("enabled", True),
            cooldown_s=d.get("cooldown_s", DEFAULT_COOLDOWN_S),
            max_fires=d.get("max_fires"),
            source=d.get("source", "user"),
            created=d.get("created", time.time()),
            fires=d.get("fires", 0), last_fired=d.get("last_fired", 0.0))

    @property
    def privileged(self) -> bool:
        return any(a.kind in PRIVILEGED_ACTIONS for a in self.actions)


class RuleEngine:
    """Evaluation + execution engine. No UI, no threads of its own —
    caller drives ``tick()``/``handle_event()``."""

    def __init__(self, path: Optional[Path] = None,
                 policy=None, registry=None,
                 governor_ok: Optional[Callable[[], bool]] = None,
                 webhook_sender: Optional[Callable] = None,
                 notifier: Optional[Callable] = None,
                 file_writer: Optional[Callable] = None,
                 principal_factory: Optional[Callable] = None):
        self.path = Path(path) if path else None
        self.policy = policy
        self.registry = registry            # command_palette.CommandRegistry
        self.governor_ok = governor_ok      # () -> bool; False = skip firing
        self.webhook_sender = webhook_sender
        self.notifier = notifier
        self.file_writer = file_writer
        self.principal_factory = principal_factory or (
            lambda: self._default_principal())
        self.rules: Dict[str, Rule] = {}
        self.history: List[Dict[str, Any]] = []
        self._firing = False                # loop guard
        self._recent_fires: List[float] = []
        self._load()

    @staticmethod
    def _default_principal():
        from core.policy import Principal
        return Principal(id="automation", kind="workflow")

    # -- persistence ---------------------------------------------------------------

    def _load(self):
        if not self.path or not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for r in data.get("rules", []):
                rule = Rule.from_dict(r)
                # model_output rules reload disabled unless user re-enabled
                if rule.source == "model_output":
                    rule.enabled = False
                self.rules[rule.id] = rule
        except Exception:
            self.rules = {}

    def save(self):
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1,
                   "rules": [r.to_dict() for r in self.rules.values()]}
        self.path.write_text(json.dumps(payload, indent=2),
                             encoding="utf-8")

    # -- CRUD + validation ----------------------------------------------------------

    def _validate(self, rule: Rule, user_confirmed: bool):
        if rule.trigger.get("kind") not in TRIGGER_KINDS:
            raise RuleError(f"bad trigger kind "
                            f"'{rule.trigger.get('kind')}'")
        if len(rule.conditions) > MAX_CONDITIONS:
            raise RuleError(f"too many conditions "
                            f"(>{MAX_CONDITIONS})")
        for c in rule.conditions:
            if c.op not in OPS:
                raise RuleError(f"bad condition op '{c.op}'")
            if not c.field:
                raise RuleError("condition missing field")
        if not rule.actions:
            raise RuleError("rule has no actions")
        for a in rule.actions:
            if a.kind not in ACTION_KINDS:
                raise RuleError(f"bad action kind '{a.kind}'")
        if rule.privileged and not user_confirmed:
            raise RuleError(
                "privileged rule (file/network/command actions) "
                "requires explicit user confirmation")
        if rule.source == "model_output" and rule.privileged:
            raise RuleError(
                "model_output cannot create privileged rules")

    def create(self, name: str, trigger: Dict, actions: List[Action],
               conditions: Optional[List[Condition]] = None,
               enabled: bool = True, cooldown_s: float = DEFAULT_COOLDOWN_S,
               max_fires: Optional[int] = None,
               source: str = "user",
               user_confirmed: bool = False) -> Rule:
        rule = Rule(id=uuid.uuid4().hex[:10], name=name,
                    trigger=dict(trigger),
                    conditions=list(conditions or []),
                    actions=list(actions), enabled=enabled,
                    cooldown_s=cooldown_s, max_fires=max_fires,
                    source=source)
        self._validate(rule, user_confirmed)
        if source == "model_output":
            rule.enabled = False      # never auto-armed
        self.rules[rule.id] = rule
        self.save()
        return rule

    def set_enabled(self, rule_id: str, enabled: bool,
                    user_confirmed: bool = False) -> Rule:
        r = self.rules[rule_id]
        if enabled and r.privileged and r.source == "model_output" \
                and not user_confirmed:
            raise RuleError("model_output privileged rules require "
                            "user confirmation to enable")
        r.enabled = enabled
        self.save()
        return r

    def delete(self, rule_id: str) -> bool:
        if rule_id in self.rules:
            del self.rules[rule_id]
            self.save()
            return True
        return False

    # -- condition evaluation ---------------------------------------------------------

    @staticmethod
    def _resolve(field: str, payload: Dict[str, Any]) -> Any:
        cur = payload
        for part in field.split("."):
            if isinstance(cur, dict):
                cur = cur.get(part)
            elif isinstance(cur, (list, tuple)) and part.isdigit():
                i = int(part)
                cur = cur[i] if i < len(cur) else None
            else:
                return None
            if cur is None:
                return None
        return cur

    def _check(self, c: Condition, payload: Dict[str, Any]):
        """-> (passed, detail). Whitelisted ops only — no eval()."""
        v = self._resolve(c.field, payload)
        want = c.value
        op = c.op
        if op == "exists":
            return v is not None, f"{c.field} exists={v is not None}"
        if op == "missing":
            return v is None, f"{c.field} missing={v is None}"
        if v is None:
            return False, f"{c.field} absent"
        try:
            if op == "eq":
                ok = v == want
            elif op == "ne":
                ok = v != want
            elif op == "gt":
                ok = v > want
            elif op == "gte":
                ok = v >= want
            elif op == "lt":
                ok = v < want
            elif op == "lte":
                ok = v <= want
            elif op == "contains":
                ok = want in v if isinstance(v, (str, list, dict)) \
                    else False
            elif op == "not_contains":
                ok = not (want in v) if isinstance(
                    v, (str, list, dict)) else True
            elif op == "matches":
                import re
                ok = bool(re.search(str(want), str(v)))
            else:
                return False, f"bad op {op}"
        except Exception as e:
            return False, f"compare error: {e}"
        return bool(ok), f"{c.field}={v!r} {op} {want!r} -> {ok}"

    def explain(self, rule: Rule, payload: Dict[str, Any]
                ) -> Dict[str, Any]:
        """Dry-run explanation — no side effects."""
        checks = [self._check(c, payload) for c in rule.conditions]
        matched = all(ok for ok, _ in checks)
        return {
            "rule": rule.id, "name": rule.name,
            "would_fire": matched and rule.enabled,
            "conditions": [{"field": c.field, "op": c.op,
                            "passed": ok, "detail": d}
                           for c, (ok, d) in zip(rule.conditions, checks)],
            "enabled": rule.enabled,
            "cooldown_remaining": max(
                0.0, rule.cooldown_s -
                (time.time() - rule.last_fired))
            if rule.last_fired else 0.0,
            "fires": rule.fires,
            "max_fires": rule.max_fires}

    def dry_run(self, rule: Rule, payload: Dict[str, Any]
                ) -> Dict[str, Any]:
        """Evaluate fully (incl. rate limits) without executing."""
        ex = self.explain(rule, payload)
        ex["rate_ok"] = self._rate_ok()
        ex["would_execute"] = (ex["would_fire"] and ex["rate_ok"]
                               and self._cooldown_ok(rule)
                               and not self._maxed(rule))
        return ex

    # -- firing gates ------------------------------------------------------------------

    def _cooldown_ok(self, rule: Rule) -> bool:
        return time.time() - rule.last_fired >= rule.cooldown_s

    def _maxed(self, rule: Rule) -> bool:
        return rule.max_fires is not None and rule.fires >= rule.max_fires

    def _rate_ok(self) -> bool:
        now = time.time()
        self._recent_fires = [t for t in self._recent_fires
                              if now - t < 60]
        return len(self._recent_fires) < MAX_FIRES_PER_MIN

    # -- execution ------------------------------------------------------------------------

    def _authorize_action(self, rule: Rule, action: Action,
                          payload: Dict[str, Any]) -> bool:
        """Policy gate for privileged actions. Non-privileged always ok."""
        if action.kind not in PRIVILEGED_ACTIONS:
            return True
        if self.policy is None:
            # no policy engine → privileged actions denied (fail closed)
            return False
        from core.policy import Operation, Resource
        cat = {"webhook": "network_egress",
               "write_file": "file_write",
               "command": "tool_execute"}.get(action.kind,
                                              "tool_execute")
        try:
            d = self.policy.authorize(
                self.principal_factory(),
                Operation(category=cat, action=action.kind,
                          args_hash=rule.id),
                Resource(scope=f"rule:{rule.id}"))
            return bool(d.allowed)
        except Exception:
            return False

    def _run_action(self, rule: Rule, action: Action,
                    payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self._authorize_action(rule, action, payload):
            return {"ok": False,
                    "error": f"policy denied '{action.kind}'"}
        p = action.params
        try:
            if action.kind == "log":
                return {"ok": True, "logged": p.get("message", "")}
            if action.kind == "notify":
                if self.notifier:
                    self.notifier(rule.name, p.get("message", ""),
                                  payload)
                return {"ok": True}
            if action.kind == "command":
                if self.registry is None:
                    return {"ok": False, "error": "no command registry"}
                res = self.registry.execute(
                    p["command_id"], p.get("args", {}),
                    confirmed=bool(p.get("confirmed", False)))
                return {"ok": bool(res.get("ok")),
                        "result": res}
            if action.kind == "webhook":
                if self.webhook_sender is None:
                    return {"ok": False,
                            "error": "no webhook sender configured"}
                self.webhook_sender(p["url"], payload)
                return {"ok": True}
            if action.kind == "write_file":
                if self.file_writer is None:
                    return {"ok": False,
                            "error": "no file writer configured"}
                self.file_writer(p["path"], p.get("content", ""))
                return {"ok": True}
        except Exception as e:
            return {"ok": False,
                    "error": f"{type(e).__name__}: {e}"}
        return {"ok": False, "error": f"unknown action {action.kind}"}

    def _fire(self, rule: Rule, payload: Dict[str, Any],
              trigger_desc: str) -> Dict[str, Any]:
        results = []
        for a in rule.actions:
            results.append({"action": a.kind,
                            **self._run_action(rule, a, payload)})
        rule.fires += 1
        rule.last_fired = time.time()
        rec = {
            "rule_id": rule.id, "name": rule.name,
            "trigger": trigger_desc, "ts": time.time(),
            "payload_keys": sorted(payload.keys())[:10],
            "results": results,
            "all_ok": all(r.get("ok") for r in results)}
        self.history.append(rec)
        self.history = self.history[-HISTORY_MAX:]
        self._recent_fires.append(time.time())
        self.save()
        return rec

    def _maybe_fire(self, rule: Rule, payload: Dict[str, Any],
                    trigger_desc: str) -> Optional[Dict]:
        """All gates before firing — bounded, rate-limited, cooled."""
        if self._firing or not rule.enabled:
            return None
        if self.governor_ok is not None and not self.governor_ok():
            return {"skipped": "governor"}
        if not self._rate_ok():
            return {"skipped": "rate_limit"}
        if not self._cooldown_ok(rule):
            return {"skipped": "cooldown"}
        if self._maxed(rule):
            return {"skipped": "max_fires"}
        # conditions
        for c in rule.conditions:
            ok, _ = self._check(c, payload)
            if not ok:
                return {"skipped": "condition_failed"}
        self._firing = True
        try:
            return self._fire(rule, payload, trigger_desc)
        finally:
            self._firing = False

    # -- trigger entry points ------------------------------------------------------------

    def handle_event(self, event_name: str,
                     payload: Optional[Dict] = None) -> List[Dict]:
        """Event trigger. Events emitted while a rule is firing are
        ignored — automations can't recursively trigger themselves."""
        if self._firing:
            return []
        payload = payload or {}
        fired = []
        for rule in list(self.rules.values())[:MAX_RULES_EVAL_PER_TICK]:
            t = rule.trigger
            if t.get("kind") != "event" or t.get("event") != event_name:
                continue
            r = self._maybe_fire(rule, payload,
                                 f"event:{event_name}")
            if r and "skipped" not in r:
                fired.append(r)
        return fired

    def tick(self, now: Optional[float] = None,
             metrics: Optional[Dict[str, float]] = None) -> List[Dict]:
        """Drive interval + resource triggers. Caller schedules this —
        separate from UI. ``metrics`` is an injectable snapshot (e.g.
        governor.status())."""
        now = now or time.time()
        fired = []
        metrics = metrics or {}
        for rule in list(self.rules.values())[:MAX_RULES_EVAL_PER_TICK]:
            t = rule.trigger
            kind = t.get("kind")
            if kind == "interval":
                every = float(t.get("every_s", 60))
                if rule.last_fired and now - rule.last_fired < every:
                    continue
                payload = {"now": now, "rule": rule.name}
                r = self._maybe_fire(rule, payload,
                                     f"interval:{every}s")
            elif kind == "resource":
                metric = t.get("metric", "")
                val = metrics.get(metric)
                if val is None:
                    continue
                cmp_op = t.get("cmp", "gt")
                thr = float(t.get("threshold", 0))
                ok = {"gt": val > thr, "gte": val >= thr,
                      "lt": val < thr, "lte": val <= thr,
                      "eq": val == thr}.get(cmp_op, False)
                if not ok:
                    continue
                payload = {"metric": metric, "value": val,
                           "threshold": thr}
                r = self._maybe_fire(rule, payload,
                                     f"resource:{metric}{cmp_op}{thr}")
            elif kind == "manual":
                continue      # manual rules only fire via trigger_manual
            else:
                continue
            if r and "skipped" not in r:
                fired.append(r)
        return fired

    def trigger_manual(self, rule_id: str,
                       payload: Optional[Dict] = None) -> Dict:
        rule = self.rules.get(rule_id)
        if not rule:
            return {"error": "unknown rule"}
        return self._maybe_fire(rule, payload or {},
                                "manual") or {"skipped": "gated"}

    # -- inspection ------------------------------------------------------------------------

    def list_rules(self) -> List[Dict[str, Any]]:
        return [{**r.to_dict(),
                 "privileged": r.privileged,
                 "last_result": self.history[-1]
                 if self.history and
                 self.history[-1]["rule_id"] == r.id else None}
                for r in self.rules.values()]

    def history_for(self, rule_id: Optional[str] = None,
                    limit: int = 50) -> List[Dict]:
        h = self.history if rule_id is None else \
            [x for x in self.history if x["rule_id"] == rule_id]
        return h[-limit:]
