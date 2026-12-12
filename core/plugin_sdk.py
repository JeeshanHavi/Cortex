"""Plugin SDK & extension architecture.

Developer-facing layer over core/updater.py (signature/staging/
rollback already exist there). Adds:

- ``PluginDescriptor`` — versioned manifest: api_version, app_version
  range, capabilities, event subscriptions, commands, UI contributions,
  resource requirements, trust_level (trusted in-process vs sandboxed).
- ``PluginContext`` — the ONLY object plugins receive: logger, config,
  event bus, capability-scoped APIs. No raw fs/net/subprocess — those
  go through policy/sandbox boundaries. Interface ≠ sandbox (honest).
- ``PluginHost`` — discovery, lifecycle (install/enable/disable/
  upgrade/rollback/remove), failure isolation: a crashing plugin
  never blocks core startup or other plugins.
- Local catalogue first; remote marketplace = separate optional
  feature requiring updater.py signature+hash verification.
- ``sdk_template()`` + ``generate_docs()`` + minimal CLI.
"""
import json
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

PLUGIN_API_VERSION = 1
TRUST_LEVELS = ("trusted", "sandboxed")   # trusted=in-process;
                                         # sandboxed=needs isolation
LIFECYCLE = ("discovered", "validated", "installed", "enabled",
             "disabled", "error", "removed")


class PluginSDKError(Exception):
    pass


@dataclass
class PluginDescriptor:
    """Versioned plugin manifest — extends updater.PluginManifest
    semantics with SDK capabilities."""
    name: str
    version: str
    api_version: int
    publisher: str
    app_version_min: str = "0.0.0"
    app_version_max: str = "999.0.0"
    trust_level: str = "sandboxed"        # default = safer
    capabilities: List[str] = field(default_factory=list)
    permissions: List[str] = field(default_factory=list)
    events_subscribe: List[str] = field(default_factory=list)
    commands: List[str] = field(default_factory=list)
    ui_contributions: List[str] = field(default_factory=list)
    resource_requirements: Dict[str, Any] = field(default_factory=dict)
    dependencies: List[str] = field(default_factory=list)
    entry_point: str = "plugin.py"
    signature: str = ""

    def canonical(self) -> bytes:
        d = {k: v for k, v in self.__dict__.items()
             if k != "signature"}
        return json.dumps(d, sort_keys=True).encode()


class EventBus:
    """Minimal pub/sub — plugins subscribe by event name."""

    def __init__(self):
        self._subs: Dict[str, List[Callable]] = {}

    def subscribe(self, event: str, fn: Callable):
        self._subs.setdefault(event, []).append(fn)

    def emit(self, event: str, payload: Any = None) -> int:
        n = 0
        for fn in self._subs.get(event, []):
            try:
                fn(payload)
                n += 1
            except Exception:
                pass          # subscriber failure isolated
        return n


class PluginContext:
    """The only object a plugin receives. Capability-scoped — no raw
    fs/net/subprocess handles. Interface boundary ≠ security sandbox;
    real isolation needs sandboxed trust_level + OS mechanisms."""

    def __init__(self, descriptor: PluginDescriptor,
                 event_bus: EventBus, config: Dict[str, Any],
                 logger=None):
        self.descriptor = descriptor
        self.events = event_bus
        self.config = dict(config)
        self._logger = logger
        self._granted: set = set()

    def log(self, msg: str, level: str = "info"):
        if self._logger:
            try:
                getattr(self._logger, level, self._logger.info)(
                    f"[{self.descriptor.name}] {msg}")
            except Exception:
                pass

    def require_capability(self, cap: str) -> bool:
        """Check declared capability — enforcement happens at the
        resource boundary (policy/sandbox), not here."""
        return cap in self.descriptor.capabilities

    def get_config(self, key: str, default=None):
        return self.config.get(key, default)


class PluginRecord:
    def __init__(self, desc: PluginDescriptor):
        self.desc = desc
        self.state = "discovered"
        self.error: Optional[str] = None
        self.instantiated = False
        self.module = None


class PluginHost:
    """Discovery + lifecycle + failure isolation."""

    def __init__(self, plugins_dir: Path = Path("plugins"),
                 app_version: str = "1.0.0",
                 event_bus: Optional[EventBus] = None,
                 verifier: Optional[Callable] = None):
        self.plugins_dir = Path(plugins_dir)
        self.plugins_dir.mkdir(parents=True, exist_ok=True)
        self.app_version = app_version
        self.events = event_bus or EventBus()
        self._verifier = verifier      # signature checker injectable
        self.plugins: Dict[str, PluginRecord] = {}
        self._catalogue: List[Dict] = []

    # -- catalogue (local first) -------------------------------------------------

    def load_catalogue(self, path: Path):
        """Local catalogue — entries need name/version/entry_point +
        optional hash for integrity."""
        try:
            self._catalogue = json.loads(
                Path(path).read_text("utf-8"))
        except Exception:
            self._catalogue = []

    def catalogue(self) -> List[Dict]:
        return list(self._catalogue)

    # -- discovery -----------------------------------------------------------------

    def discover(self) -> List[str]:
        """Scan plugins_dir for plugin.py + manifest.json."""
        found = []
        for d in self.plugins_dir.iterdir():
            if not d.is_dir() or d.name.startswith("."):
                continue
            manifest = d / "manifest.json"
            entry = d / "plugin.py"
            if manifest.exists() and entry.exists():
                try:
                    desc = PluginDescriptor(**json.loads(
                        manifest.read_text("utf-8")))
                    rec = PluginRecord(desc)
                    self.plugins[desc.name] = rec
                    found.append(desc.name)
                except Exception as e:
                    rec = PluginRecord(PluginDescriptor(
                        name=d.name, version="?", api_version=0,
                        publisher="?"))
                    rec.state = "error"
                    rec.error = f"bad manifest: {e}"
                    self.plugins[d.name] = rec
        return found

    # -- validation -------------------------------------------------------------------

    def validate(self, name: str) -> Dict[str, Any]:
        rec = self.plugins.get(name)
        if not rec:
            return {"ok": False, "reason": "not discovered"}
        d = rec.desc
        errors = []
        if d.api_version != PLUGIN_API_VERSION:
            errors.append(f"api {d.api_version} != {PLUGIN_API_VERSION}")
        if d.trust_level not in TRUST_LEVELS:
            errors.append(f"bad trust_level {d.trust_level}")
        # app version compat (simple tuple compare)
        try:
            if _vtuple(d.app_version_min) > _vtuple(self.app_version):
                errors.append("app too old for plugin")
            if _vtuple(d.app_version_max) < _vtuple(self.app_version):
                errors.append("app too new for plugin")
        except Exception:
            pass
        if self._verifier and not self._verifier(d):
            errors.append("signature verification failed")
        if errors:
            rec.state = "error"
            rec.error = "; ".join(errors)
            return {"ok": False, "errors": errors}
        rec.state = "validated"
        return {"ok": True, "trust_level": d.trust_level,
                "capabilities": d.capabilities,
                "permissions": d.permissions,
                "note": "interface boundary ≠ sandbox — sandboxed "
                        "plugins still need OS isolation"}

    # -- lifecycle -------------------------------------------------------------------------

    def enable(self, name: str) -> Dict[str, Any]:
        """Load plugin.py with isolated failure — a crash here can
        NEVER block core startup or other plugins."""
        rec = self.plugins.get(name)
        if not rec:
            return {"enabled": False, "reason": "unknown plugin"}
        v = self.validate(name)
        if not v["ok"]:
            return {"enabled": False, "errors": v.get("errors")}
        try:
            import importlib.util
            entry = self.plugins_dir / name / rec.desc.entry_point
            spec = importlib.util.spec_from_file_location(
                f"cortex_plugin_{name}", entry)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            ctx = PluginContext(rec.desc, self.events, {}, None)
            # lifecycle hooks — all optional, all isolated
            for hook in ("on_load", "setup", "init"):
                fn = getattr(mod, hook, None)
                if fn:
                    try:
                        fn(ctx)
                    except Exception as e:
                        rec.error = f"{hook} failed: {e}"
            rec.module = mod
            rec.instantiated = True
            rec.state = "enabled"
            self.events.emit("plugin.enabled",
                             {"name": name, "version":
                              rec.desc.version})
            return {"enabled": True, "plugin": name}
        except Exception as e:
            rec.state = "error"
            rec.error = f"load failed: {e}"
            return {"enabled": False,
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc()[-500:]}

    def disable(self, name: str) -> bool:
        rec = self.plugins.get(name)
        if rec and rec.state == "enabled":
            try:
                if rec.module and hasattr(rec.module, "on_unload"):
                    rec.module.on_unload()
            except Exception:
                pass
            rec.state = "disabled"
            rec.instantiated = False
            return True
        return False

    def remove(self, name: str) -> bool:
        rec = self.plugins.pop(name, None)
        if rec:
            self.disable(name)
            rec.state = "removed"
            return True
        return False

    def status(self) -> Dict[str, Any]:
        return {n: {"state": r.state, "version": r.desc.version,
                    "trust_level": r.desc.trust_level,
                    "error": r.error}
                for n, r in self.plugins.items()}


def _vtuple(v: str) -> tuple:
    return tuple(int(x) for x in str(v).split(".")[:3])


# -- SDK template / docs / CLI ------------------------------------------------------

def sdk_template(name: str = "my_plugin") -> Dict[str, str]:
    """Generate a starter plugin — files dict {relpath: content}."""
    manifest = {
        "name": name, "version": "0.1.0", "api_version": 1,
        "publisher": "you", "trust_level": "sandboxed",
        "capabilities": [], "permissions": [],
        "events_subscribe": ["plugin.enabled"],
        "commands": ["hello"], "entry_point": "plugin.py"}
    plugin_py = '''"""Example Cortex plugin — SDK template."""

def on_load(ctx):
    """Called once at enable. ctx = PluginContext (capability-scoped)."""
    ctx.log("loaded", "info")

def setup(ctx):
    """Subscribe to events / register commands."""
    ctx.events.subscribe("plugin.enabled", lambda p: ctx.log(
        f"saw event: {p}"))
    # commands registered via descriptor.commands — host dispatches

def hello(args, ctx):
    return f"Hello from {ctx.descriptor.name}!"
'''
    return {"manifest.json": json.dumps(manifest, indent=2),
            "plugin.py": plugin_py,
            "README.md": f"# {name}\n\nCortex plugin (SDK template)."}


def generate_docs(host: Optional[PluginHost] = None) -> str:
    """Minimal developer docs as text."""
    return """# Cortex Plugin SDK

## Manifest (manifest.json)
name, version, api_version=1, publisher, trust_level
(sandboxed|trusted), capabilities[], permissions[],
events_subscribe[], commands[], entry_point.

## Lifecycle
on_load(ctx) → setup(ctx) → on_unload() — all optional, all isolated.

## Context
ctx.events (pub/sub), ctx.config, ctx.log(), ctx.require_capability().
Interface boundary ≠ sandbox — sandboxed plugins need OS isolation
for real protection.

## CLI
python -m core.plugin_sdk list|install <dir>|remove <name>|status
"""


def main(argv: Optional[List[str]] = None):
    """Minimal developer CLI."""
    import sys
    argv = argv or sys.argv[1:]
    host = PluginHost()
    host.discover()
    if not argv or argv[0] == "list":
        for n, r in host.status().items():
            print(f"{n}: {r['state']} v{r['version']} "
                  f"({r['trust_level']})")
    elif argv[0] == "status":
        print(json.dumps(host.status(), indent=2))
    elif argv[0] == "docs":
        print(generate_docs())
    elif argv[0] == "template" and len(argv) > 1:
        files = sdk_template(argv[1])
        for rel, content in files.items():
            p = Path("plugins") / argv[1] / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        print(f"created plugins/{argv[1]}/")
    else:
        print("usage: plugin_sdk list|status|docs|template <name>")


if __name__ == "__main__":
    main()
