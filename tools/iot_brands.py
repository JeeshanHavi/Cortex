"""Local-protocol control for popular smart-home brands.

No cloud accounts needed where the device speaks LAN protocols:

- **Kasa (TP-Link)**   — python-kasa, TCP 9999, just needs the IP
- **Tuya / Smart Life**— tinytuya, needs IP + local_key + device_id
- **Philips Hue**      — bridge REST API, needs bridge IP (+ light id)
- **Yeelight**         — LAN control, needs IP

Device dict fields used (all optional except what's noted):
    brand       "kasa" | "tuya" | "hue" | "yeelight"
    ip          device IP (required for all)
    local_key   Tuya local key (required for tuya)
    device_id   Tuya device id (required for tuya)
    light_id    Hue light id, e.g. "1" (optional; else first light)
    bulb_ip     Yeelight bulb IP
"""


def _kasa(ip, turn_on):
    from kasa import SmartPlug
    dev = SmartPlug(ip)
    dev.update()
    if turn_on:
        dev.turn_on()
    else:
        dev.turn_off()
    return f"Kasa device at {ip} turned {'on' if turn_on else 'off'}."


def _tuya(ip, key, dev_id, turn_on):
    import tinytuya
    dev = tinytuya.OutletDevice(dev_id, ip, key)
    dev.set_version(float(dev.version()) if hasattr(dev, "version") else 3.3)
    dev.set_status(turn_on)
    return f"Tuya device {dev_id} turned {'on' if turn_on else 'off'}."


def _hue(bridge_ip, light_id, turn_on):
    import json
    import urllib.request
    # Hue bridge requires a username (created once via button press).
    # Stored in DataBase/hue_username.txt after first pairing.
    import paths
    f = paths.DATA_DIR / "hue_username.txt"
    user = f.read_text().strip() if f.exists() else ""
    if not user:
        return ("Hue not paired yet — press the bridge button, then "
                "tell Cortex 'pair hue'.")
    lid = light_id or "1"
    state = {"on": turn_on}
    req = urllib.request.Request(
        f"http://{bridge_ip}/api/{user}/lights/{lid}/state",
        data=json.dumps(state).encode(), method="PUT",
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=8) as r:
            out = json.loads(r.read())
        if isinstance(out, list) and out and "error" in out[0]:
            return f"Hue error: {out[0]['error'].get('description')}"
        return f"Hue light {lid} turned {'on' if turn_on else 'off'}."
    except Exception as e:
        return f"Hue error: {e}"


def _yeelight(ip, turn_on):
    import socket
    cmd = "turn on" if turn_on else "turn off"
    with socket.create_connection((ip, 55443), timeout=5) as s:
        s.sendall(f"{cmd} 1 r\r\n".encode())
        s.recv(128)
    return f"Yeelight at {ip} turned {'on' if turn_on else 'off'}."


_BRANDS = {"kasa": _kasa, "tuya": _tuya, "hue": _hue,
           "yeelight": _yeelight}


def control(dev, turn_on):
    """Control a registered device via its local brand protocol.

    ``dev`` is a device dict from iot.load_devices(). Returns a reply
    string, or None if the device isn't a brand-local device.
    """
    brand = (dev.get("brand") or "").lower()
    ip = (dev.get("ip") or dev.get("bulb_ip") or "").strip()
    fn = _BRANDS.get(brand)
    if not fn or not ip:
        return None
    name = dev.get("name", ip)
    try:
        if brand == "kasa":
            msg = _kasa(ip, turn_on)
        elif brand == "tuya":
            key = dev.get("local_key") or ""
            did = dev.get("device_id") or ""
            if not key or not did:
                return (f"'{name}' needs local_key + device_id "
                        "(get them via tinytuya wizard).")
            msg = _tuya(ip, key, did, turn_on)
        elif brand == "hue":
            msg = _hue(ip, dev.get("light_id") or "", turn_on)
        else:
            msg = _yeelight(ip, turn_on)
        return f"{name}: {msg}"
    except Exception as e:
        return f"{name} ({brand}) failed: {e}"


def discover():
    """Find Kasa devices on the LAN (python-kasa discovery)."""
    try:
        from kasa import Discover
        found = []
        for dev in Discover.discover(timeout=3):
            found.append({"ip": dev.host if hasattr(dev, "host") else "?",
                          "brand": "kasa",
                          "model": str(getattr(dev, "model", "?"))})
        return found
    except Exception:
        return []
