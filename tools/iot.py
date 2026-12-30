"""IoT / smart-home control.

Two backends, auto-detected:

1. **Home Assistant** — set ``ha_url`` + ``ha_token`` in
   ``DataBase/iot_settings.json`` (or via the API Settings UI). Commands
   like "turn on the living room light" search your HA entities and call
   the right service.

2. **Webhook devices** — define devices in ``DataBase/iot_devices.json``::

       {"devices": [{"name": "garage door", "on_url": "https://...",
                     "off_url": "https://..."}]}

   Works with IFTTT, SmartThings, Node-RED, or any HTTP endpoint.
"""

import json
import re
import urllib.request

import paths

SETTINGS_PATH = paths.DATA_DIR / "iot_settings.json"
DEVICES_PATH = paths.DATA_DIR / "iot_devices.json"


def _load_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


_JSON_CACHE = {}


def _cached_json(path, default):
    """JSON file read cached by mtime — these are hit on every command."""
    key = str(path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        mtime = None
    ent = _JSON_CACHE.get(key)
    if ent is not None and ent[0] == mtime:
        return ent[1]
    data = _load_json(path, default)
    _JSON_CACHE[key] = (mtime, data)
    return data


def load_settings():
    return _cached_json(SETTINGS_PATH, {})


def save_settings(data):
    SETTINGS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    _JSON_CACHE.pop(str(SETTINGS_PATH), None)


def load_devices():
    return _cached_json(DEVICES_PATH, {}).get("devices", [])


def _ha_request(method, path, token, payload=None):
    url = load_settings().get("ha_url", "").rstrip("/") + path
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


def _ha_configured():
    s = load_settings()
    return bool(s.get("ha_url") and s.get("ha_token"))


def _find_entity(name):
    """Search HA states for an entity whose id/attributes mention ``name``."""
    s = load_settings()
    states = _ha_request("GET", "/api/states", s["ha_token"])
    needle = name.lower()
    scored = []
    for st in states:
        eid = st.get("entity_id", "")
        attrs = st.get("attributes", {}) or {}
        friendly = str(attrs.get("friendly_name", "")).lower()
        haystack = f"{eid} {friendly}".lower()
        if needle in haystack:
            # Prefer switches/lights over sensors
            domain = eid.split(".")[0]
            priority = {"light": 0, "switch": 1, "fan": 2, "cover": 3,
                        "media_player": 4}.get(domain, 9)
            scored.append((priority, eid, st.get("state")))
    scored.sort()
    return scored[0] if scored else None


def _ha_call(name, turn_on):
    s = load_settings()
    found = _find_entity(name)
    if not found:
        return f"No Home Assistant entity matching '{name}'."
    _, entity_id, _ = found
    domain = entity_id.split(".")[0]
    try:
        _ha_request("POST", f"/api/services/{domain}/turn_{'on' if turn_on else 'off'}",
                    s["ha_token"], {"entity_id": entity_id})
        return f"{entity_id} turned {'on' if turn_on else 'off'}."
    except Exception as e:
        return f"Home Assistant error: {e}"


def _device_call(name, turn_on):
    needle = name.lower()
    for dev in load_devices():
        if needle in str(dev.get("name", "")).lower():
            # brand-local protocol (kasa/tuya/hue/yeelight) first
            if dev.get("brand"):
                try:
                    from tools import iot_brands
                    reply = iot_brands.control(dev, turn_on)
                    if reply:
                        return reply
                except Exception:
                    pass
            url = dev.get("on_url") if turn_on else dev.get("off_url")
            if not url:
                return f"Device '{dev['name']}' has no {'on' if turn_on else 'off'} URL."
            try:
                req = urllib.request.Request(url, method="POST")
                with urllib.request.urlopen(req, timeout=10):
                    pass
                return f"{dev['name']} turned {'on' if turn_on else 'off'}."
            except Exception as e:
                return f"Device '{dev['name']}' failed: {e}"
    return f"No IoT device matching '{name}'."


def control(name, turn_on):
    """Turn a smart device on/off by name (HA first, then webhooks)."""
    name = (name or "").strip()
    if not name:
        return "Control what? Give me a device name."
    if _ha_configured():
        return _ha_call(name, turn_on)
    return _device_call(name, turn_on)


def status():
    if _ha_configured():
        try:
            s = load_settings()
            states = _ha_request("GET", "/api/states", s["ha_token"])
            return f"Home Assistant connected — {len(states)} entities."
        except Exception as e:
            return f"Home Assistant configured but unreachable: {e}"
    devices = load_devices()
    if devices:
        names = ", ".join(d.get("name", "?") for d in devices[:8])
        return f"Webhook mode — {len(devices)} device(s): {names}"
    return ("IoT not configured. Set Home Assistant URL+token or add "
            "webhook devices in DataBase/iot_devices.json.")


# ------------------------------------------------------------------
# Extended control: setpoints, dimming, colors, locks, covers, sensors
# ------------------------------------------------------------------

def _find_state(name):
    """Best-matching HA entity as a full state dict, or None."""
    if not _ha_configured():
        return None
    s = load_settings()
    states = _ha_request("GET", "/api/states", s["ha_token"])
    needle = name.lower()
    scored = []
    for st in states:
        eid = st.get("entity_id", "")
        attrs = st.get("attributes", {}) or {}
        hay = f"{eid} {attrs.get('friendly_name', '')}".lower()
        if needle in hay:
            domain = eid.split(".")[0]
            priority = {"light": 0, "switch": 1, "fan": 2, "cover": 3,
                        "lock": 4, "climate": 5, "media_player": 6,
                        "sensor": 7, "binary_sensor": 8}.get(domain, 9)
            scored.append((priority, st))
    scored.sort(key=lambda t: t[0])
    return scored[0][1] if scored else None


def _svc(domain, service, entity_id, data=None):
    s = load_settings()
    payload = {"entity_id": entity_id}
    if data:
        payload.update(data)
    _ha_request("POST", f"/api/services/{domain}/{service}",
                s["ha_token"], payload)


def _clean_name(name):
    name = re.sub(r"^(?:the|a|an|my|our)\s+", "", name.strip().lower())
    return re.sub(r"\s+(?:please|for me)$", "", name).strip()


def _ha_act(st, action, value=None):
    """Perform ``action`` on an HA entity; return reply or None."""
    eid = st["entity_id"]
    domain = eid.split(".")[0]
    attrs = st.get("attributes", {}) or {}
    label = attrs.get("friendly_name") or eid
    try:
        if action == "on":
            _svc(domain, "turn_on", eid)
        elif action == "off":
            _svc(domain, "turn_off", eid)
        elif action == "set_temp" and domain == "climate":
            _svc("climate", "set_temperature", eid,
                 {"temperature": float(value)})
        elif action == "dim" and domain == "light":
            _svc("light", "turn_on", eid,
                 {"brightness_pct": max(1, min(100, int(value)))})
        elif action == "dim" and domain == "fan":
            _svc("fan", "set_percentage", eid,
                 {"percentage": max(1, min(100, int(value)))})
        elif action == "color" and domain == "light":
            _svc("light", "turn_on", eid, {"color_name": str(value)})
        elif action in ("lock", "unlock") and domain == "lock":
            _svc("lock", action, eid)
        elif action in ("open", "close") and domain == "cover":
            _svc("cover", f"{action}_cover", eid)
        else:
            return None
    except Exception as e:
        return f"{label}: {e}"
    return f"{label} — {action}."


def _query_state(name, expected=None):
    st = _find_state(name)
    if st is None:
        return None
    eid = st["entity_id"]
    domain = eid.split(".")[0]
    attrs = st.get("attributes", {}) or {}
    label = attrs.get("friendly_name") or eid
    state = st.get("state", "?")
    unit = attrs.get("unit_of_measurement") or ""
    if domain == "binary_sensor":
        # on/off -> open/closed style wording when it looks like a contact
        dev_class = attrs.get("device_class", "")
        if dev_class in ("door", "window", "garage_door", "opening"):
            state = "open" if state == "on" else "closed"
    extras = []
    for k in ("current_temperature", "temperature", "humidity",
              "battery_level", "brightness"):
        if k in attrs:
            extras.append(f"{k.replace('_', ' ')} {attrs[k]}")
    reply = f"{label}: {state}{unit}"
    if extras:
        reply += " (" + ", ".join(extras[:3]) + ")"
    if expected and state.lower() != expected.lower():
        reply += f" — expected {expected}?"
    return reply


def act(user_input):
    """Extended smart-home command. Returns a reply only when it actually
    handles a real device — otherwise None so other handlers can try."""
    q = (user_input or "").strip()
    if not q:
        return None
    ql = q.lower()
    if not _ha_configured() and not load_devices():
        return None

    # --- status queries: 'is the garage open', 'thermostat temperature',
    #     'front door status' ---
    m = re.match(r"^(?:is|are)\s+(.+?)\s+"
                 r"(open|closed|on|off|locked|unlocked)\s*\??$", ql)
    if m:
        return _query_state(_clean_name(m.group(1)), m.group(2))
    m = re.match(r"^(.+?)\s+(?:status|state)\s*\??$", ql)
    if m:
        return _query_state(_clean_name(m.group(1)))
    m = re.match(r"^(?:what(?:'s| is)\s+)?(?:the\s+)?(?:room\s+)?"
                 r"temperature\s+(?:of|in|at)\s+(.+?)\s*\??$", ql)
    if m:
        return _query_state(_clean_name(m.group(1)))

    if not _ha_configured():
        return None  # webhook devices only support on/off via control()

    # --- actions: 'set thermostat to 22', 'dim lights to 50%',
    #     'set bedroom light to warm white', 'lock the door',
    #     'open the garage' ---
    m = re.match(r"^set\s+(.+?)\s+to\s+(.+)$", ql)
    if m:
        name, value = _clean_name(m.group(1)), m.group(2).strip()
        st = _find_state(name)
        if st is None:
            return None  # could be 'set volume to 50' — not ours
        if re.fullmatch(r"-?\d+(?:\.\d+)?", value):
            domain = st["entity_id"].split(".")[0]
            if domain == "climate":
                action, val = "set_temp", value
            elif domain in ("light", "fan"):
                action, val = "dim", value
            else:
                return None
        elif domain_is(st, "light"):
            action, val = "color", value
        else:
            return None
        return _ha_act(st, action, val)

    m = re.match(r"^dim\s+(.+?)(?:\s+to\s+(\d+)\s*%)?\s*$", ql)
    if m:
        name = _clean_name(m.group(1))
        st = _find_state(name)
        if st is None:
            return None
        return _ha_act(st, "dim", m.group(2) or "50")

    m = re.match(r"^(lock|unlock|open|close)\s+(.+)$", ql)
    if m:
        name = _clean_name(m.group(2))
        st = _find_state(name)
        if st is None:
            return None
        return _ha_act(st, m.group(1))

    return None


def domain_is(st, domain):
    return st.get("entity_id", "").split(".")[0] == domain


# ------------------------------------------------------------------
# Device registry — named smart devices with types
# ------------------------------------------------------------------

DEVICE_TYPES = {
    "plug":    {"label": "Smart Plug",    "icon": "POWER"},
    "bulb":    {"label": "Smart Bulb",    "icon": "LIGHTBULB"},
    "tv":      {"label": "Smart TV",      "icon": "TV"},
    "camera":  {"label": "Camera / CCTV", "icon": "VIDEO_CAMERA_FRONT"},
    "speaker": {"label": "Smart Speaker", "icon": "SPEAKER"},
    "sensor":  {"label": "Sensor",        "icon": "SENSORS"},
    "custom":  {"label": "Custom",        "icon": "WEBHOOK"},
}

# port -> likely device kind, used by scan_network()
_PORT_GUESSES = {
    554: "camera (RTSP)", 8554: "camera (RTSP)", 8000: "camera/NVR",
    8080: "camera/web", 8888: "camera/NVR", 49152: "camera/NVR",
    8555: "Android device", 6668: "smart device (Tuya)",
    9999: "smart plug", 23: "generic device", 21: "generic device",
    80: "web device", 443: "web device", 445: "PC/NAS",
    34567: "smart device", 502: "industrial (Modbus)",
    1883: "MQTT broker", 8123: "Home Assistant",
}
_SCAN_PORTS = sorted(_PORT_GUESSES)


def save_devices(devices):
    DEVICES_PATH.write_text(json.dumps({"devices": devices}, indent=2),
                            encoding="utf-8")
    _JSON_CACHE.pop(str(DEVICES_PATH), None)


def add_device(name, dtype="custom", **fields):
    """Add or update a named device. Returns the device dict."""
    devices = load_devices()
    dev = {"name": name.strip(), "type": dtype}
    dev.update({k: v for k, v in fields.items() if v})
    for i, d in enumerate(devices):
        if d.get("name", "").lower() == dev["name"].lower():
            devices[i] = dev
            save_devices(devices)
            return dev
    devices.append(dev)
    save_devices(devices)
    return dev


def remove_device(name):
    devices = [d for d in load_devices()
               if d.get("name", "").lower() != name.lower()]
    save_devices(devices)


def _local_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


def scan_network(timeout=0.4, progress=None):
    """Probe the local /24 for common IoT ports.

    Returns [{ip, ports:{port:guess}, guess}] — 'guess' is the most
    likely device type label. Runs threaded; ~15-30s for a full subnet.
    """
    import socket
    from concurrent.futures import ThreadPoolExecutor
    ip = _local_ip()
    if not ip or ip.startswith("127."):
        return []
    base = ".".join(ip.split(".")[:3])
    hosts = [f"{base}.{i}" for i in range(1, 255)]

    def probe(host):
        open_ports = {}
        for port in _SCAN_PORTS:
            try:
                with socket.create_connection((host, port), timeout) as s:
                    open_ports[port] = _PORT_GUESSES[port]
            except Exception:
                pass
        return host, open_ports

    found = []
    with ThreadPoolExecutor(max_workers=96) as ex:
        for host, ports in ex.map(probe, hosts):
            if ports:
                # most specific guess: prefer camera/NVR-ish labels
                guess = next((g for p, g in sorted(ports.items(),
                                                 reverse=True)
                              if "camera" in g or "NVR" in g),
                             next(iter(ports.values())))
                found.append({"ip": host, "ports": ports, "guess": guess})
                if progress:
                    progress(f"found {host} — {guess}")
    found.sort(key=lambda d: d["ip"])
    return found


def device_icon(dev):
    return DEVICE_TYPES.get(dev.get("type", "custom"),
                            DEVICE_TYPES["custom"])["icon"]


def device_kind(dev):
    return DEVICE_TYPES.get(dev.get("type", "custom"),
                            DEVICE_TYPES["custom"])["label"]
