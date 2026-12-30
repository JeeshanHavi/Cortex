"""Inference data-path helpers — bounded, reusable stream buffers.

Audit context: this application performs NO in-process tensor work —
tokenization, kernel execution, and device transfers all happen inside
the Ollama server process or remote APIs. The Python-side data path is
prompt assembly → HTTP/NDJSON parse → string accumulation → UI render.

The one measurable inefficiency found: the chat drainer re-joined the
entire accumulated reply on EVERY streamed chunk — O(n²) copying for an
n-chunk response. ``StreamAccumulator`` fixes that with a memoized join:
the full text is rebuilt at most once per drain cycle, not per chunk.

Ownership rules:
- One accumulator per request; never shared across concurrent requests.
- ``text()`` returns an immutable ``str`` snapshot — callers may retain
  it safely; the accumulator's internal list is never exposed.
- ``reset()`` returns the buffer to the pool for reuse ONLY when the
  caller owns it exclusively (single-flight per request guaranteed by
  the ``_busy`` flag in the UI / per-call scope in ``llm``).
"""

from __future__ import annotations

import threading
from typing import List, Optional


class StreamAccumulator:
    """Bounded chunk collector with memoized text assembly.

    - ``append`` is O(chunk); ``text()`` is O(total) but memoized —
      repeated calls cost O(1) until the next append.
    - ``max_bytes`` truncates the OLDEST content first (keeps the tail,
      which is what a streaming UI renders) — memory stays bounded on
      pathological responses.
    - Thread-safe for append/text from different threads (the producer
      appends on the worker thread; the consumer reads on the UI loop).
    """

    __slots__ = ("_parts", "_text", "_dirty", "_bytes", "_max_bytes",
                 "_lock", "chunks", "joins", "bytes_seen")

    def __init__(self, max_bytes: int = 400_000):
        self._parts: List[str] = []
        self._text: str = ""
        self._dirty = False
        self._bytes = 0
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        # observability counters
        self.chunks = 0
        self.joins = 0
        self.bytes_seen = 0

    def append(self, chunk: str) -> None:
        if not chunk:
            return
        with self._lock:
            self._parts.append(chunk)
            self._bytes += len(chunk)
            self.chunks += 1
            self.bytes_seen += len(chunk)
            self._dirty = True
            # bound: drop oldest parts until under the cap
            while self._bytes > self._max_bytes and len(self._parts) > 1:
                dropped = self._parts.pop(0)
                self._bytes -= len(dropped)

    def text(self) -> str:
        """Current accumulated text; re-joins only when dirty."""
        with self._lock:
            if self._dirty:
                self._text = "".join(self._parts)
                self._dirty = False
                self.joins += 1
            return self._text

    def reset(self) -> None:
        """Clear for reuse. Caller must own the accumulator exclusively."""
        with self._lock:
            self._parts.clear()
            self._text = ""
            self._dirty = False
            self._bytes = 0
            self.chunks = 0
            self.joins = 0
            self.bytes_seen = 0

    @property
    def size_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def stats(self) -> dict:
        with self._lock:
            return {"chunks": self.chunks, "joins": self.joins,
                    "bytes": self.bytes_seen,
                    "size_bytes": self._bytes,
                    "parts": len(self._parts)}


def stream_stats_note(acc: Optional[StreamAccumulator]) -> str:
    """One-line observability string for execution records."""
    if acc is None:
        return ""
    s = acc.stats()
    return (f"stream: {s['chunks']} chunks, {s['joins']} joins, "
            f"{s['bytes']}B")
