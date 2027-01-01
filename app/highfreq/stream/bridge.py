"""Persistent async JSONL subprocess bridge to rust/stream_core (SIM-ONLY)."""

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path

LOG = logging.getLogger(__name__)
DEFAULT_STREAM_BINARY = Path(__file__).resolve().parents[3] / "rust/stream_core/target/debug/stream-core"
_VENUES = ("spot", "usdm")
_PIPE_LIMIT = 8 * 1024 * 1024


class StreamBridge:
    """Line-delimited async stdio bridge to the persistent Rust stream-core engine."""

    def __init__(self, binary: Path | str | None = None) -> None:
        self.binary = Path(binary or os.environ.get("NEUCAST_STREAM_CORE_BIN") or DEFAULT_STREAM_BINARY)
        self._proc: asyncio.subprocess.Process | None = None
        self._write_lock = asyncio.Lock()
        self._stderr_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> "StreamBridge":
        await self.start()
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def start(self) -> None:
        if self._proc is not None and self._proc.returncode is None:
            return
        pipe = asyncio.subprocess.PIPE
        self._proc = await asyncio.create_subprocess_exec(
            str(self.binary), stdin=pipe, stdout=pipe, stderr=pipe, limit=_PIPE_LIMIT,
        )
        self._stderr_task = asyncio.create_task(self._drain_stderr(self._proc))

    @staticmethod
    async def _drain_stderr(proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        while raw := await proc.stderr.readline():
            LOG.warning("stream-core stderr: %s", raw.decode("utf-8", errors="replace").rstrip()[:500])

    async def _write(self, data: bytes) -> None:
        async with self._write_lock:
            if self._proc is None or self._proc.stdin is None or self._proc.returncode is not None:
                raise RuntimeError("StreamBridge subprocess is not running")
            self._proc.stdin.write(data)
            await self._proc.stdin.drain()

    async def send(self, payload: dict) -> None:
        if not isinstance(payload, dict):
            raise TypeError("payload must be a dict")
        line = json.dumps(payload, allow_nan=False, separators=(",", ":")) + "\n"
        await self._write(line.encode("utf-8"))

    async def send_raw_ws(self, venue: str, recv_ms: int, raw_json: str | bytes) -> None:
        if venue not in _VENUES or isinstance(recv_ms, bool):
            raise ValueError(f"Invalid WS envelope arguments: venue={venue!r}, recv_ms={recv_ms!r}")
        text = raw_json.decode("utf-8", errors="replace") if isinstance(raw_json, (bytes, bytearray)) else str(raw_json)
        clean = text.replace("\r", " ").replace("\n", " ").strip()
        if not clean.startswith("{"):
            return
        await self._write(f'{{"op":"ws","venue":"{venue}","recv_ms":{int(recv_ms)},"msg":{clean}}}\n'.encode("utf-8"))

    async def recv(self) -> dict | None:
        if self._proc is None or self._proc.stdout is None:
            return None
        while True:
            raw = await self._proc.stdout.readline()
            if not raw:
                return None
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                LOG.warning("Skipping malformed stream-core stdout line: %r", line[:160])
                continue
            if isinstance(obj, dict):
                return obj
            LOG.warning("Skipping non-dict stream-core stdout payload: %s", type(obj).__name__)

    async def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        stderr_task, self._stderr_task = self._stderr_task, None
        if proc.stdin is not None:
            with contextlib.suppress(OSError, RuntimeError, asyncio.TimeoutError):
                async with self._write_lock:
                    proc.stdin.close()
                    await asyncio.wait_for(proc.stdin.wait_closed(), timeout=0.5)
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                try:
                    await asyncio.wait_for(proc.wait(), timeout=1.0)
                except asyncio.TimeoutError:
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await proc.wait()
        if stderr_task is not None:
            stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stderr_task
