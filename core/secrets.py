"""Secrets vault & credential lifecycle.

Audit finding: ``brain/llm.py`` reads ``settings["api_key"]`` — provider
keys live in plaintext settings JSON alongside ordinary config. This
vault moves them to OS-backed secure storage.

Backend priority (first available wins):
1. ``keyring`` → Windows Credential Manager / macOS Keychain / SecretService
2. DPAPI (Windows CryptProtectData via ctypes) — machine+user bound,
   no extra deps, genuinely secure on Windows
3. Neither → ``SecureStorageUnavailable`` — NEVER a plaintext fallback.
   Plaintext files are explicitly rejected, not silently used.

Rules:
- Secrets never enter logs, prompts, diagnostics, or source — ``redact()``
  scrubs registered secret values from any string.
- ``mask()`` for display: shows prefix+suffix only.
- Migration from plaintext settings requires EXPLICIT confirmation and
  reports per-key results — never silently moves secrets to weaker storage.
- ``shutdown()`` drops in-memory copies.
"""
import base64
import ctypes
import json
import os
import struct
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


class VaultError(Exception):
    pass


class SecureStorageUnavailable(VaultError):
    pass


@dataclass
class Credential:
    provider: str
    name: str                    # e.g. "openai", "anthropic", "ollama"
    masked: str
    created: float
    rotated_from: Optional[str] = None


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class _KeyringBackend:
    name = "keyring"

    def __init__(self):
        import keyring
        self._kr = keyring

    def set(self, service: str, key: str, value: str):
        self._kr.set_password(service, key, value)

    def get(self, service: str, key: str) -> Optional[str]:
        return self._kr.get_password(service, key)

    def delete(self, service: str, key: str):
        try:
            self._kr.delete_password(service, key)
        except Exception:
            pass


class _DPAPIBackend:
    """Windows DPAPI — CryptProtectData/CryptUnprotectData.
    Machine+user bound; no key material stored anywhere."""
    name = "dpapi"
    _SERVICE = "CortexVault"

    def _blob(self, data: bytes):
        class DATA_BLOB(ctypes.Structure):
            _fields_ = [("cbData", ctypes.c_ulong),
                        ("pbData", ctypes.POINTER(ctypes.c_char))]
        buf = ctypes.create_string_buffer(data)
        return DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(
            ctypes.c_char))), buf

    def set(self, service: str, key: str, value: str):
        if os.name != "nt":
            raise SecureStorageUnavailable("DPAPI is Windows-only")
        data = value.encode()
        blob_in, _keep = self._blob(data)
        blob_out = self._blob(b"")[0]
        if not ctypes.windll.crypt32.CryptProtectData(
                ctypes.byref(blob_in), None, None, None, None, 0,
                ctypes.byref(blob_out)):
            raise VaultError("CryptProtectData failed")
        try:
            raw = ctypes.string_at(blob_out.pbData, blob_out.cbData)
        finally:
            ctypes.windll.kernel32.LocalFree(blob_out.pbData)
        self._write(service, key, base64.b64encode(raw).decode())

    def get(self, service: str, key: str) -> Optional[str]:
        if os.name != "nt":
            raise SecureStorageUnavailable("DPAPI is Windows-only")
        enc = self._read(service, key)
        if enc is None:
            return None
        raw = base64.b64decode(enc)
        blob_in, _k = self._blob(raw)
        blob_out = self._blob(b"")[0]
        if not ctypes.windll.crypt32.CryptUnprotectData(
                ctypes.byref(blob_in), None, None, None, None, 0,
                ctypes.byref(blob_out)):
            raise VaultError("CryptUnprotectData failed — wrong user/machine?")
        try:
            return ctypes.string_at(blob_out.pbData,
                                    blob_out.cbData).decode()
        finally:
            ctypes.windll.kernel32.LocalFree(blob_out.pbData)

    def delete(self, service: str, key: str):
        p = self._path(service, key)
        if p.exists():
            p.unlink()

    def _path(self, service: str, key: str) -> Path:
        # DPAPI-encrypted blobs stored per-user — the FILE is ciphertext,
        # useless without this user+machine's DPAPI keys
        base = Path(os.environ.get("LOCALAPPDATA",
                                   tempfile.gettempdir())) / \
            "CortexVault"
        base.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_"
                       for c in f"{service}:{key}")
        return base / f"{safe}.dpapi"

    def _write(self, service: str, key: str, b64: str):
        # atomic write, no plaintext ever touches disk
        p = self._path(service, key)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(b64)
        os.replace(tmp, p)

    def _read(self, service: str, key: str) -> Optional[str]:
        p = self._path(service, key)
        return p.read_text() if p.exists() else None


def _detect_backend():
    try:
        import keyring  # noqa
        return _KeyringBackend()
    except ImportError:
        pass
    if os.name == "nt":
        return _DPAPIBackend()
    return None


# ---------------------------------------------------------------------------
# Vault
# ---------------------------------------------------------------------------

class SecretsVault:
    """Credential lifecycle: store/get/delete/mask/validate/rotate/redact."""

    _SERVICE = "CortexAI"

    def __init__(self, backend=None):
        self._backend = backend if backend is not None else _detect_backend()
        if self._backend is None:
            raise SecureStorageUnavailable(
                "no secure credential storage available "
                "(keyring absent, not Windows) — refusing plaintext "
                "fallback")
        self.backend_name = self._backend.name
        self._secrets: Dict[str, str] = {}   # in-memory cache, cleared on shutdown
        self._meta: Dict[str, Credential] = {}

    # -- CRUD -----------------------------------------------------------------

    def set(self, provider: str, name: str, secret: str,
            validate: bool = True) -> Credential:
        if not secret or not isinstance(secret, str):
            raise VaultError("secret must be a non-empty string")
        if validate:
            ok, why = self.validate(provider, secret)
            if not ok:
                raise VaultError(f"credential validation failed: {why}")
        key = f"{provider}:{name}"
        self._backend.set(self._SERVICE, key, secret)
        self._secrets[key] = secret
        prev = self._meta.get(key)
        cred = Credential(provider=provider, name=name,
                          masked=self.mask(secret),
                          created=time.time(),
                          rotated_from=prev.masked if prev else None)
        self._meta[key] = cred
        return cred

    def get(self, provider: str, name: str) -> Optional[str]:
        key = f"{provider}:{name}"
        if key in self._secrets:
            return self._secrets[key]
        val = self._backend.get(self._SERVICE, key)
        if val is not None:
            self._secrets[key] = val
        return val

    def delete(self, provider: str, name: str) -> bool:
        key = f"{provider}:{name}"
        existed = key in self._meta or \
            self._backend.get(self._SERVICE, key) is not None
        self._backend.delete(self._SERVICE, key)
        self._secrets.pop(key, None)
        self._meta.pop(key, None)
        return existed

    def list(self) -> List[Credential]:
        return list(self._meta.values())

    def mask(self, secret: str) -> str:
        if len(secret) <= 8:
            return "***"
        return f"{secret[:4]}...{secret[-4:]}"

    # -- validation -------------------------------------------------------------

    @staticmethod
    def validate(provider: str, secret: str) -> tuple:
        """Provider-specific format checks. Returns (ok, reason)."""
        rules = {
            "openai": lambda s: s.startswith(("sk-", "sk-proj-")),
            "anthropic": lambda s: s.startswith("sk-ant-"),
            "github": lambda s: s.startswith(("ghp_", "github_pat_")),
            "generic": lambda s: len(s) >= 8,
        }
        rule = rules.get(provider.lower(), rules["generic"])
        return (True, "format ok") if rule(secret) else \
            (False, f"doesn't match {provider} format")

    # -- lifecycle -----------------------------------------------------------------

    def rotate(self, provider: str, name: str, new_secret: str,
               revoke_old: bool = True) -> Credential:
        """Replace credential. Old value overwritten (providers don't
        share a revoke API) — documented honestly."""
        old = self.get(provider, name)
        cred = self.set(provider, name, new_secret)
        if revoke_old and old:
            cred.rotated_from = self.mask(old)
        return cred

    def redact(self, text: str) -> str:
        """Scrub all known secrets from arbitrary text — logs, errors,
        HTTP output, subprocess args."""
        out = text
        for key, val in self._secrets.items():
            if val and val in out:
                out = out.replace(val, f"[REDACTED:{key}]")
        # also scrub anything that looks like a known provider key format
        out = __import__("re").sub(
            r"sk-(?:proj-|ant-)?[A-Za-z0-9_\-]{10,}", "[REDACTED:key]",
            out)
        return out

    def shutdown(self):
        """Drop in-memory secret copies — call on app exit."""
        self._secrets.clear()

    # -- migration -----------------------------------------------------------------

    @staticmethod
    def migrate_plaintext(settings: Dict[str, Any],
                          vault: "SecretsVault",
                          secret_keys: List[str],
                          confirm: bool = False) -> Dict[str, Any]:
        """Move plaintext secrets OUT of settings into the vault.

        NEVER silent: requires confirm=True. Reports per-key result.
        Plaintext is only removed from the returned settings dict —
        caller decides whether to persist (and must NOT back it up).
        """
        if not confirm:
            return {"migrated": [], "skipped": secret_keys,
                    "reason": "confirmation required — plaintext "
                              "secrets are never moved silently"}
        migrated, failed = [], []
        new_settings = dict(settings)
        for k in secret_keys:
            v = settings.get(k)
            if not v:
                continue
            provider = "generic"
            for p in ("openai", "anthropic", "github"):
                if k.lower().startswith(p) or p in k.lower():
                    provider = p
                    break
            try:
                vault.set(provider, k, str(v), validate=False)
                new_settings.pop(k, None)
                migrated.append(k)
            except Exception as e:
                failed.append({"key": k, "error": str(e)})
        return {"migrated": migrated, "failed": failed,
                "remaining_plaintext": [k for k in secret_keys
                                        if k in new_settings],
                "warning": "do NOT write new_settings to backups or "
                           "version control while plaintext remains"}
