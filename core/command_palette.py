"""Command palette & contextual actions.

Typed command descriptors behind a searchable palette. Seeing a
command in the palette doesn't authorize it — permissions get
re-checked at execution, params are re-validated, destructive
operations need confirmation, and preview stays separate from
execute.

Named ``command_palette`` rather than ``commands`` because
``core/commands.py`` already exists — it's the intent-handler
module ``core/router.py`` uses.

- ``Command`` — id, label, description, param specs, availability
  check, permission category, destructive flag, preview/execute
  handlers, shortcut.
- ``CommandRegistry`` — rejects duplicate ids and shortcuts,
  handles search and context filtering, keeps bounded recents, and
  runs ``execute`` with a fresh authorization check.
- Plugin commands come and go with the plugin lifecycle.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

MAX_RECENTS = 20


class CommandError(Exception):
    pass


class PermissionDenied(CommandError):
    pass


class ParamError(CommandError):
    pass


@dataclass
class Param:
    name: str
    type: str = "str"              # str|int|float|bool|choice
    required: bool = False
    choices: Optional[List[str]] = None
    default: Any = None


@dataclass
class Command:
    id: str
    label: str
    description: str = ""
    params: List[Param] = field(default_factory=list)
    availability: Optional[Callable[[Dict], bool]] = None
    permission: Optional[str] = None     # policy category required
    destructive: bool = False
    preview: bool = False                 # preview-only vs executes
    handler: Optional[Callable] = None    # (args, ctx) -> result
    shortcut: Optional[str] = None        # e.g. "ctrl+k"
    plugin: Optional[str] = None          # owning plugin name

    def available(self, context: Dict[str, Any]) -> bool:
        if self.availability is None:
            return True
        try:
            return bool(self.availability(context))
        except Exception:
            return False


class CommandRegistry:
    """Registry + palette model + safe execution."""

    def __init__(self, policy=None):
        self._commands: Dict[str, Command] = {}
        self._shortcuts: Dict[str, str] = {}   # shortcut -> cmd id
        self._recents: List[str] = []
        self.policy = policy                    # core.policy engine
        self._ctx_provider: Optional[Callable] = None

    def set_context_provider(self, fn: Callable[[], Dict[str, Any]]):
        """fn() -> current context dict — called fresh at execute
        time so permission/context changes are honored."""
        self._ctx_provider = fn

    # -- registration ----------------------------------------------------------------

    def register(self, cmd: Command) -> Command:
        if cmd.id in self._commands:
            raise CommandError(f"duplicate command id '{cmd.id}'")
        if cmd.shortcut:
            if cmd.shortcut in self._shortcuts:
                raise CommandError(
                    f"shortcut '{cmd.shortcut}' already bound to "
                    f"'{self._shortcuts[cmd.shortcut]}'")
            self._shortcuts[cmd.shortcut] = cmd.id
        self._commands[cmd.id] = cmd
        return cmd

    def unregister_plugin(self, plugin_name: str) -> int:
        """Remove all commands owned by a plugin — plugin removal
        can't leave dangling commands."""
        doomed = [cid for cid, c in self._commands.items()
                  if c.plugin == plugin_name]
        for cid in doomed:
            c = self._commands.pop(cid)
            if c.shortcut:
                self._shortcuts.pop(c.shortcut, None)
        return len(doomed)

    def get(self, cmd_id: str) -> Optional[Command]:
        return self._commands.get(cmd_id)

    # -- discovery ----------------------------------------------------------------------

    def search(self, query: str = "",
               context: Optional[Dict[str, Any]] = None
               ) -> List[Dict[str, Any]]:
        """Search available commands — context filters availability."""
        ctx = context if context is not None else self._context()
        q = query.lower().strip()
        out = []
        for c in self._commands.values():
            if not c.available(ctx):
                continue
            hay = f"{c.id} {c.label} {c.description}".lower()
            if q and q not in hay:
                continue
            out.append({
                "id": c.id, "label": c.label,
                "description": c.description,
                "shortcut": c.shortcut,
                "destructive": c.destructive,
                "preview": c.preview,
                "plugin": c.plugin,
                "requires_permission": c.permission,
                "params": [{"name": p.name, "required": p.required,
                            "type": p.type} for p in c.params]})
        # recents first when no query
        if not q:
            recent_ids = set(self._recents[-MAX_RECENTS:])
            out.sort(key=lambda x: (x["id"] not in recent_ids,
                                    self._recents.index(x["id"])
                                    if x["id"] in recent_ids else 0))
        return out

    def by_shortcut(self, shortcut: str) -> Optional[Command]:
        cid = self._shortcuts.get(shortcut)
        return self._commands.get(cid) if cid else None

    def _context(self) -> Dict[str, Any]:
        if self._ctx_provider:
            try:
                return self._ctx_provider()
            except Exception:
                return {}
        return {}

    # -- execution -------------------------------------------------------------------------

    def _validate_params(self, cmd: Command,
                         args: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for p in cmd.params:
            v = args.get(p.name, p.default)
            if v is None and p.required:
                raise ParamError(f"missing required param '{p.name}'")
            if v is None:
                continue
            if p.type == "int":
                try:
                    v = int(v)
                except (TypeError, ValueError):
                    raise ParamError(f"'{p.name}' must be int")
            elif p.type == "float":
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    raise ParamError(f"'{p.name}' must be float")
            elif p.type == "bool":
                v = bool(v)
            elif p.type == "choice":
                if p.choices and v not in p.choices:
                    raise ParamError(
                        f"'{p.name}' must be one of {p.choices}")
            out[p.name] = v
        return out

    def execute(self, cmd_id: str, args: Optional[Dict] = None,
                confirmed: bool = False,
                principal: Any = None) -> Dict[str, Any]:
        """Execute with FRESH checks: availability re-evaluated,
        params re-validated, permission re-authorized NOW — context
        may have changed since palette opened."""
        cmd = self._commands.get(cmd_id)
        if not cmd:
            return {"ok": False, "error": f"unknown command '{cmd_id}'"}
        # fresh context — not the palette-open snapshot
        ctx = self._context()
        if not cmd.available(ctx):
            return {"ok": False,
                    "error": "command no longer available in "
                             "current context"}
        # destructive → confirmation required
        if cmd.destructive and not confirmed:
            return {"ok": False, "needs_confirmation": True,
                    "label": cmd.label,
                    "warning": f"'{cmd.label}' is destructive — "
                               f"confirm to proceed"}
        # params
        try:
            clean = self._validate_params(cmd, args or {})
        except ParamError as e:
            return {"ok": False, "error": str(e)}
        # permission re-check at execution boundary
        if cmd.permission and self.policy is not None:
            try:
                from core.policy import Principal, Operation, Resource
                p = principal or Principal(id="palette", kind="user")
                d = self.policy.authorize(
                    p, Operation(category=cmd.permission,
                                 action=cmd.id),
                    Resource(scope=f"command:{cmd.id}"))
                if not d.allowed:
                    return {"ok": False,
                            "error": f"permission denied: "
                                     f"{d.reason}"}
            except Exception as e:
                return {"ok": False,
                        "error": f"policy check failed: {e}"}
        if cmd.handler is None:
            return {"ok": False, "error": "no handler registered"}
        # execute — result is actual outcome, not assumed
        try:
            result = cmd.handler(clean, ctx)
            self._recents.append(cmd_id)
            self._recents = self._recents[-MAX_RECENTS:]
            return {"ok": True, "result": result, "command": cmd_id}
        except Exception as e:
            return {"ok": False,
                    "error": f"{type(e).__name__}: {e}"}

    # -- palette view model ------------------------------------------------------------------

    def palette_view(self, query: str = "",
                     context: Optional[Dict] = None
                     ) -> Dict[str, Any]:
        """Data for UI rendering — search + recents + categories."""
        cmds = self.search(query, context)
        recent_set = set(self._recents[-MAX_RECENTS:])
        return {
            "commands": cmds,
            "n_results": len(cmds),
            "recent": [c for c in cmds if c["id"] in recent_set],
            "query": query,
            "note": "visibility ≠ authorization — execute() "
                    "re-checks permissions"}
